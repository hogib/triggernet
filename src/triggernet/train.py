r"""Train the triggering kernel and score it against the baselines.

    triggernet train --catalog-path catalogs/catalog_current.csv

    triggernet train --catalog-path catalogs/catalog_current.csv \
        --hold-out-regions 39,39 41,30

Trains a convolutional correction to smoothed seismicity, pooled across
regions, and reports information gain per earthquake against two baselines: the
long-term map the model corrects, and the regime-switched blend from `ratemap`.

The loss is the evaluation metric. Both are the negative log-likelihood of the
events that occurred under the forecast map, so a training curve and a result
are the same quantity and there is no gap between what is optimised and what is
reported.

Two held-out sets, answering different questions. The **temporal** split is
always applied: the last years of the archive are never trained on. The
**regional** split is optional and stricter -- whole regions withheld, kept at
least 400 km from any training region, testing whether the kernel transfers to
crust the model has never seen.
"""
import argparse
import csv
import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from triggernet.baselines import RegimeSwitchedBlend, blend, smoothed_map
from triggernet.dataset import (RegionData, WindowDataset, candidate_regions,
                                collate, split_regions)
from triggernet.evaluate import ScoreSet, WindowScore, log_likelihood
from triggernet.features import channel_names, fit_standardiser
from triggernet import runio
from triggernet.model import TriggerNet, event_nll
from triggernet.seeding import seed_everything


def add_args(p):
    """Adds the training flags.

    Args:
        p: The parser to add to.

    Returns:
        The same parser.
    """
    p.add_argument("--catalog-path", required=True,
                   help="catalogue CSV with Date/Latitude/Longitude/Magnitude")
    p.add_argument("--span", nargs=2, default=["2007-01-01", "2025-09-18"],
                   metavar=("START", "END"), help="the archive to work over")
    p.add_argument("--train-until", default="2019-01-01", metavar="DATE",
                   help="origins before this train the model")
    p.add_argument("--val-until", default="2022-01-01", metavar="DATE",
                   help="origins between --train-until and this select the "
                        "epoch; origins after it are the temporal test set")

    g = p.add_argument_group("regions")
    g.add_argument("--lats", nargs="+", type=float,
                   default=[37.0, 39.0, 41.0], metavar="LAT",
                   help="centre latitudes of the candidate regions")
    g.add_argument("--lons", nargs="+", type=float,
                   default=[27.0, 30.0, 33.0, 36.0, 39.0, 42.0], metavar="LON",
                   help="centre longitudes of the candidate regions")
    g.add_argument("--radius-km", type=float, default=150.0,
                   help="disc radius of each region")
    g.add_argument("--hold-out-regions", nargs="*", default=[], metavar="LAT,LON",
                   help="withhold these regions entirely, to test whether the "
                        "kernel transfers to crust the model never saw. Any "
                        "training region within 400km of one is dropped so no "
                        "aftershock sequence spans the split.")

    g = p.add_argument_group("forecast")
    g.add_argument("--grid-size", type=int, default=16, metavar="N",
                   help="cells per side")
    g.add_argument("--min-mag", type=float, default=3.0,
                   help="completeness threshold of the events being forecast "
                        "and mapped")
    g.add_argument("--sigma", type=float, default=2.0,
                   help="smoothing kernel width of the long-term map, in cells")
    g.add_argument("--forward-days", type=float, default=7.0, metavar="D",
                   help="length of the window each forecast covers")
    g.add_argument("--min-history", type=int, default=200, metavar="N",
                   help="events required before an origin is used")

    g = p.add_argument_group("baseline")
    g.add_argument("--alpha", type=float, default=0.5,
                   help="weight the regime-switched blend puts on the recent map")
    g.add_argument("--mainshock-mag", type=float, default=4.5,
                   help="magnitude that opens the post-mainshock regime")
    g.add_argument("--mainshock-days", type=float, default=30.0, metavar="D",
                   help="how long the regime stays open")
    g.add_argument("--recent-days", type=float, default=7.0, metavar="D",
                   help="lookback the blend's recent map is built from")

    g = p.add_argument_group("model")
    g.add_argument("--width", type=int, default=32, help="filters per block")
    g.add_argument("--depth", type=int, default=3, help="convolution blocks")
    g.add_argument("--dropout", type=float, default=0.1)

    g = p.add_argument_group("training")
    g.add_argument("--epochs", type=int, default=60)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--weight-decay", type=float, default=1e-4)
    g.add_argument("--patience", type=int, default=8,
                   help="epochs without val improvement before stopping")
    g.add_argument("--seeds", default="42,43,44",
                   help="comma-separated seeds; results are reported per seed "
                        "and pooled")
    g.add_argument("--num-workers", type=int, default=2)
    g.add_argument("--save-dir", default=None, metavar="DIR",
                   help="keep each seed's best weights, the scores and a "
                        "provenance record here (see runio.py); `triggernet "
                        "export` reads it")
    return p


def baseline_scores(dataset, args):
    """Scores both baselines over a dataset's samples.

    Args:
        dataset: A `WindowDataset`.
        args: The parsed arguments of the run.

    Returns:
        Dict with `long` (the long-term map against uniform) and `blend` (the
        regime-switched blend against the long-term map) `ScoreSet`s, and
        `long_ll`, the per-sample long-term log-likelihoods every other result
        is referenced to.
    """
    from triggernet.baselines import uniform_map
    rule = RegimeSwitchedBlend(args.alpha, args.mainshock_mag,
                               args.mainshock_days)
    rec = np.timedelta64(int(round(args.recent_days * 24)), "h")
    sets = {"long": ScoreSet("long-term vs uniform"),
            "blend": ScoreSet("regime blend vs long-term")}
    long_ll = []
    for rd, o, target_cells in dataset.samples:
        past = rd.times < o
        long_map = smoothed_map(rd.cells[past], rd.spec, args.sigma)
        recent_cells = rd.cells[past & (rd.times >= o - rec)]
        recent_map = smoothed_map(recent_cells, rd.spec, args.sigma)
        a = rule.alpha(o, rd.mainshock_times, n_recent=len(recent_cells))
        ll_long = log_likelihood(long_map, target_cells)
        long_ll.append(ll_long)
        sets["long"].windows.append(WindowScore(
            origin=o, n_events=len(target_cells), log_lik=ll_long,
            reference_log_lik=log_likelihood(uniform_map(rd.spec), target_cells)))
        sets["blend"].windows.append(WindowScore(
            origin=o, n_events=len(target_cells),
            log_lik=log_likelihood(blend(long_map, recent_map, a), target_cells),
            reference_log_lik=ll_long, alpha=a))
    return {**sets, "long_ll": np.array(long_ll)}


def score_model(model, dataset, long_ll, device, args):
    """Scores the model over a dataset, referenced to the long-term map.

    Args:
        model: The trained `TriggerNet`.
        dataset: A `WindowDataset`.
        long_ll: Per-sample long-term log-likelihoods from `baseline_scores`.
        device: Torch device.
        args: The parsed arguments of the run.

    Returns:
        A `ScoreSet` of the model against the long-term map.
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate)
    out = ScoreSet("triggernet vs long-term")
    i = 0
    with torch.no_grad():
        for b in loader:
            lp = model(b["x"].to(device), b["log_prior"].to(device),
                       b["support"].to(device))
            counts = b["n_events"]
            idx = torch.arange(b["cells"].shape[1])
            valid = idx.unsqueeze(0) < counts.unsqueeze(1)
            g = lp.cpu().gather(1, b["cells"])
            per = torch.where(valid, g, torch.zeros_like(g)).sum(dim=1)
            for k in range(len(counts)):
                out.windows.append(WindowScore(
                    origin=dataset.samples[i][1], n_events=int(counts[k]),
                    log_lik=float(per[k]), reference_log_lik=float(long_ll[i])))
                i += 1
    return out


def train_one_seed(seed, train_ds, val_ds, args, device):
    """Trains one seed to its best validation epoch.

    Args:
        seed: The seed to train under.
        train_ds: Training `WindowDataset`.
        val_ds: Validation `WindowDataset`.
        args: The parsed arguments of the run.
        device: Torch device.

    Returns:
        The trained `TriggerNet`, holding its best-epoch weights.
    """
    seed_everything(seed)
    model = TriggerNet(width=args.width, depth=args.depth,
                       dropout=args.dropout).to(device)
    opt = optim.AdamW(model.parameters(), lr=args.lr,
                      weight_decay=args.weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=collate)

    def epoch_nll(loader, train):
        model.train(train)
        total, n = 0.0, 0
        for b in loader:
            lp = model(b["x"].to(device), b["log_prior"].to(device),
                       b["support"].to(device))
            loss, k = event_nll(lp, b["cells"].to(device),
                                b["n_events"].to(device))
            if train:
                (loss / max(k, 1)).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            total += float(loss.detach()); n += k
        return total / max(n, 1)

    best, best_state, stale, best_epoch = float("inf"), None, 0, 0
    t0 = time.time()
    for e in range(args.epochs):
        lr = opt.param_groups[0]["lr"]
        tr = epoch_nll(train_loader, True)
        sched.step()
        with torch.no_grad():
            va = epoch_nll(val_loader, False)
        took = (time.time() - t0) / (e + 1)
        print(f"  [seed {seed}] epoch {e + 1}/{args.epochs} "
              f"train NLL {tr:.4f}  val NLL {va:.4f}  lr {lr:.2e}  "
              f"{took:.1f} s/epoch  ETA {took * (args.epochs - e - 1):.0f} s "
              f"(at most)", flush=True)
        if va < best - 1e-5:
            best, best_state, stale = va, {k: v.clone() for k, v in
                                           model.state_dict().items()}, 0
            best_epoch = e + 1
        else:
            stale += 1
            if stale >= args.patience:
                print(f"  [seed {seed}] stopped: {args.patience} epochs without "
                      f"improvement; best epoch {best_epoch}", flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.best_val_nll, model.best_epoch = best, best_epoch
    return model


def report(name, dataset, args, model_sets):
    """Prints the baselines and every seed's model score for one split.

    Args:
        name: What this split is.
        dataset: The `WindowDataset` scored.
        args: The parsed arguments of the run.
        model_sets: List of (seed, `ScoreSet`) for the model.

    Returns:
        The printed numbers as a dict, for `results.json`.
    """
    base = baseline_scores(dataset, args)
    out = {"split": name, "n_windows": len(dataset),
           "n_events": base["long"].n_events,
           "long_vs_uniform": base["long"].bootstrap(),
           "blend_vs_long": base["blend"].bootstrap(),
           "seeds": {str(seed): s.bootstrap() for seed, s in model_sets},
           "regions": []}
    print(f"\n{'=' * 70}\n{name}: {len(dataset)} windows, "
          f"{base['long'].n_events} events\n{'=' * 70}")
    print(f"  {base['long'].describe()}")
    print(f"  {base['blend'].describe()}")
    print("  --")
    for seed, s in model_sets:
        print(f"  seed {seed}: {s.describe()}")
    igs = [s.information_gain for _, s in model_sets]
    print(f"  --\n  model mean IG/event {np.mean(igs):+.3f}   "
          f"baseline to beat {base['blend'].information_gain:+.3f}   "
          f"({'BEATS' if np.mean(igs) > base['blend'].information_gain else 'loses to'}"
          f" the regime blend)")

    # Per region, because a pooled gain can be one aftershock sequence. A result
    # that holds in most regions is a kernel; one that holds in one is an event.
    by_region = {}
    for i, (rd, _, _) in enumerate(dataset.samples):
        by_region.setdefault(rd.region.center, []).append(i)
    print("\n  per region (model mean vs regime blend):")
    wins = 0
    for centre, idx in sorted(by_region.items()):
        n_ev = sum(base["blend"].windows[i].n_events for i in idx)
        if not n_ev:
            continue
        b_ig = sum(base["blend"].windows[i].gain for i in idx) / n_ev
        m_ig = float(np.mean([sum(s.windows[i].gain for i in idx) / n_ev
                              for _, s in model_sets]))
        wins += m_ig > b_ig
        out["regions"].append({"center": list(centre), "n_windows": len(idx),
                               "n_events": n_ev, "model": m_ig, "blend": b_ig})
        print(f"    {centre[0]:>5.1f},{centre[1]:<6.1f} {len(idx):>4} windows "
              f"{n_ev:>5} events   model {m_ig:+.3f}   blend {b_ig:+.3f}"
              f"   {'win' if m_ig > b_ig else '   '}")
    print(f"  model beats the blend in {wins}/{len(by_region)} regions")
    out["model_mean_ig"] = float(np.mean(igs))
    out["wins"], out["n_regions"] = int(wins), len(by_region)
    return out


def window_rows(name, dataset, base, model_sets):
    """One row per scored window, for `windows.csv`.

    Args:
        name: The split.
        dataset: The `WindowDataset` scored.
        base: Its `baseline_scores`.
        model_sets: List of (seed, `ScoreSet`).

    Returns:
        List of dicts. Log-likelihoods are totals over the window's events;
        `alpha` is the blend's weight on recent activity (0 outside the
        post-mainshock regime).
    """
    rows = []
    for i, (rd, o, cells) in enumerate(dataset.samples):
        lw, bw = base["long"].windows[i], base["blend"].windows[i]
        row = {"split": name, "lat": rd.region.center[0], "lon": rd.region.center[1],
               "origin": str(o)[:10], "n_events": len(cells),
               "ll_uniform": lw.reference_log_lik, "ll_long": lw.log_lik,
               "ll_blend": bw.log_lik, "alpha": bw.alpha}
        for seed, s in model_sets:
            row[f"ll_seed{seed}"] = s.windows[i].log_lik
        rows.append(row)
    return rows


def prepare_data(args, quiet=False):
    """Loads the regions and cuts every split.

    Shared by `run` and by the `demo` command, so a figure and a result are
    built from identical data.

    Args:
        args: The parsed arguments of the run.
        quiet: Suppress the progress lines.

    Returns:
        Dict with `train`, `val`, `stats`, and `splits` -- a list of
        (name, `WindowDataset`) pairs, the first of which is always the
        temporal test set.

    Raises:
        SystemExit: If a held-out centre cannot be read, or no candidate
            region has enough events.
    """
    held_centres = []
    for spec in args.hold_out_regions:
        try:
            la, lo = (float(v) for v in spec.split(","))
        except ValueError:
            sys.exit(f"[ERROR] --hold-out-regions reads LAT,LON; got {spec!r}.")
        held_centres.append((la, lo))

    regions = candidate_regions(args.lats, args.lons, args.radius_km)
    train_regions, held_regions = split_regions(regions, held_centres)
    if not quiet:
        print(f"Loading {len(regions)} candidate regions "
              f"({len(held_regions)} held out)...")

    def load(rs):
        out = []
        for r in rs:
            rd = RegionData(r, args.catalog_path, args.span, args.min_mag,
                            args.mainshock_mag, args.grid_size)
            if rd.usable():
                out.append(rd)
        return out

    train_rd, held_rd = load(train_regions), load(held_regions)
    if not train_rd:
        sys.exit("[ERROR] no candidate region had enough events.")
    if not quiet:
        print(f"  {len(train_rd)} usable training regions, "
              f"{len(held_rd)} held out")
        print(f"  channels: {', '.join(channel_names())}")

    d0, d1 = np.datetime64(args.train_until), np.datetime64(args.val_until)
    end = np.datetime64(args.span[1])
    common = dict(span=args.span, forward_days=args.forward_days,
                  sigma=args.sigma, min_history=args.min_history)
    train_ds = WindowDataset(train_rd, date_range=(np.datetime64(args.span[0]), d0),
                             **common)
    stats = fit_standardiser(train_ds.raw_inputs())
    train_ds.stats = stats
    val_ds = WindowDataset(train_rd, date_range=(d0, d1), stats=stats, **common)
    test_ds = WindowDataset(train_rd, date_range=(d1, end), stats=stats, **common)
    splits = [("temporal test (unseen years, seen regions)", test_ds)]
    if held_rd:
        splits.append(("regional test (unseen crust, all years)",
                       WindowDataset(held_rd, date_range=None, stats=stats,
                                     **common)))
        # The strictest cell: crust the model never saw, in years it never
        # trained on. The two splits above each hold one of those fixed.
        splits.append(("strict test (unseen crust AND unseen years)",
                       WindowDataset(held_rd, date_range=(d1, end),
                                     stats=stats, **common)))
    if not quiet:
        print(f"  samples: train {len(train_ds)}, val {len(val_ds)}, "
              f"test {len(test_ds)}"
              + (f", held-out regions {len(splits[1][1])}" if held_rd else ""))
    return {"train": train_ds, "val": val_ds, "stats": stats, "splits": splits}


def run(args):
    """Builds the regions, trains the seeds and reports every split.

    Args:
        args: The parsed arguments of the run.

    Returns:
        0.
    """
    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir is not None:
        if (save_dir / "provenance.json").exists():
            sys.exit(f"[ERROR] {save_dir} already holds a finished run.")
        save_dir.mkdir(parents=True, exist_ok=True)
    data = prepare_data(args)
    train_ds, val_ds, splits = data["train"], data["val"], data["splits"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probe = TriggerNet(width=args.width, depth=args.depth)
    print(f"Device: {device}\n  [model] {probe.n_parameters} parameters, "
          f"correction initialised to zero (starts at the long-term map)\n",
          flush=True)

    models = []
    for seed in (int(s) for s in args.seeds.split(",")):
        m = train_one_seed(seed, train_ds, val_ds, args, device)
        models.append((seed, m))
        if save_dir is not None:
            runio.save_seed(save_dir, seed, m, data["stats"], args,
                            {"best_val_nll": m.best_val_nll,
                             "best_epoch": m.best_epoch})

    results, rows = [], []
    for name, ds in splits:
        base = baseline_scores(ds, args)
        sets = [(seed, score_model(m, ds, base["long_ll"], device, args))
                for seed, m in models]
        results.append(report(name, ds, args, sets))
        rows += window_rows(name, ds, base, sets)

    if save_dir is not None:
        runio.write_json(save_dir / "results.json", results)
        tmp = save_dir / "windows.csv.tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        tmp.replace(save_dir / "windows.csv")
        regions = sorted({s[0].region.center for s in train_ds.samples})
        runio.write_provenance(save_dir, args, started, {
            "samples": {"train": len(train_ds), "val": len(val_ds),
                        **{name: len(ds) for name, ds in splits}},
            "training_regions": [list(c) for c in regions],
            "seeds": {str(seed): {"best_epoch": m.best_epoch,
                                  "best_val_nll": m.best_val_nll}
                      for seed, m in models}})
        print(f"\nsaved to {save_dir}", flush=True)
    return 0


def main():
    """Parses `triggernet train`'s flags and runs it.

    Returns:
        The exit status.
    """
    p = argparse.ArgumentParser(
        prog="triggernet train", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(p)
    return run(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
