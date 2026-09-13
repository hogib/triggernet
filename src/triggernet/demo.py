r"""Print one real forecast beside what actually happened.

    triggernet demo --catalog-path catalogs/catalog_current.csv

    triggernet demo --catalog-path catalogs/catalog_current.csv \
        --show typical worst --date 2023-02-06

An information gain is a number, and a number does not show what the model is
doing. This renders the four maps that matter for a chosen window: the
historical map, the baseline's, the model's, and where the earthquakes
actually landed.

**Show the hard windows too.** `--show worst` picks the window the model does
worst on, and it is not a footnote: the model sharpens its forecast, which pays
about threefold when the concentration is right and costs more than a vague
forecast would when it is wrong. A demo that only shows the wins misrepresents
the method.
"""
import argparse
import sys

import numpy as np
import torch

from triggernet.baselines import RegimeSwitchedBlend, blend, smoothed_map
from triggernet.dataset import collate
from triggernet.model import TriggerNet
from triggernet.train import add_args as add_train_args
from triggernet.train import prepare_data, train_one_seed

# Light to heavy. Nine levels is about what a terminal renders legibly.
SHADES = " .:-=+*#@"


def add_args(p):
    """Adds the demo's flags on top of the training flags.

    Args:
        p: The parser to add to.

    Returns:
        The same parser.
    """
    add_train_args(p)
    g = p.add_argument_group("demo")
    g.add_argument("--show", nargs="+", default=["typical", "worst"],
                   choices=["typical", "best", "worst", "largest"],
                   help="which windows to render. typical is the median gain, "
                        "largest is the window with the most events. worst is "
                        "shown by default on purpose: a demo of only the wins "
                        "misrepresents a model that sharpens.")
    g.add_argument("--date", default=None, metavar="YYYY-MM-DD",
                   help="also render the window nearest this origin")
    g.add_argument("--min-demo-events", type=int, default=8, metavar="N",
                   help="ignore windows with fewer events than this when "
                        "choosing which to render; a handful of events cannot "
                        "distinguish two maps")
    g.add_argument("--post-only", action="store_true", default=True,
                   help="choose the rendered windows from post-mainshock ones, "
                        "where the two forecasts actually differ. Quiet "
                        "windows are summarised either way.")
    return p


def forecasts_for(model, dataset, index, device, args):
    """Every map for one window, plus what happened.

    Args:
        model: The trained `TriggerNet`.
        dataset: The `WindowDataset` the window belongs to.
        index: Which sample.
        device: Torch device.
        args: The parsed arguments of the run.

    Returns:
        Dict with `region`, `origin`, `n_events`, `alpha`, the `historical`,
        `baseline` and `model` probability maps, the `truth` count map, and
        the per-event information gains `gain_baseline` and `gain_model`.
    """
    rd, origin, actual = dataset.samples[index]
    rule = RegimeSwitchedBlend(args.alpha, args.mainshock_mag,
                               args.mainshock_days)
    past = rd.times < origin
    rec = np.timedelta64(int(round(args.recent_days * 24)), "h")
    recent_cells = rd.cells[past & (rd.times >= origin - rec)]
    historical = smoothed_map(rd.cells[past], rd.spec, args.sigma)
    a = rule.alpha(origin, rd.mainshock_times, n_recent=len(recent_cells))
    baseline = blend(historical, smoothed_map(recent_cells, rd.spec, args.sigma), a)

    batch = collate([dataset[index]])
    with torch.no_grad():
        lp = model(batch["x"].to(device), batch["log_prior"].to(device),
                   batch["support"].to(device))
    size = rd.spec.size
    predicted = lp.exp().cpu().numpy().reshape(size, size)

    n = len(actual)
    ref = np.log(historical.ravel()[actual]).sum()
    return {
        "region": rd.region, "origin": origin, "n_events": n, "alpha": a,
        "historical": historical, "baseline": baseline, "model": predicted,
        "truth": np.bincount(actual, minlength=size * size)
                   .reshape(size, size).astype(float),
        "gain_baseline": (np.log(baseline.ravel()[actual]).sum() - ref) / n,
        "gain_model": (np.log(predicted.ravel()[actual]).sum() - ref) / n,
    }


def render(maps, titles):
    """Renders several maps side by side as shaded text.

    Each map is scaled to its own maximum, so the picture shows where a
    forecast places its probability rather than how the four compare in
    absolute terms -- which the information gains below them report properly.

    Args:
        maps: The 2-D arrays to draw.
        titles: One title per map.

    Returns:
        The rendered block as a string.
    """
    cols = []
    for m, title in zip(maps, titles):
        top = m.max() or 1.0
        rows = ["".join(SHADES[min(int(v / top * (len(SHADES) - 1) + 0.5),
                                   len(SHADES) - 1)] for v in row) for row in m]
        cols.append([title.center(m.shape[1])] + rows)
    return "\n".join("   ".join(parts) for parts in zip(*cols))


def show_window(model, dataset, index, device, args):
    """Prints one window's maps and its gains.

    Args:
        model: The trained `TriggerNet`.
        dataset: The `WindowDataset`.
        index: Which sample.
        device: Torch device.
        args: The parsed arguments of the run.
    """
    f = forecasts_for(model, dataset, index, device, args)
    print(f"\n{f['region'].describe()}    origin {str(f['origin'])[:10]}    "
          f"{f['n_events']} events in the next {args.forward_days:g} days    "
          f"{'post-mainshock' if f['alpha'] else 'quiet'}\n")
    print(render([f["historical"], f["baseline"], f["model"], f["truth"]],
                 ["historical", "baseline", "triggernet", "WHAT HAPPENED"]))
    print(f"\n  information gain over the historical map:")
    print(f"    baseline    {f['gain_baseline']:+.3f} nats/event")
    print(f"    triggernet  {f['gain_model']:+.3f} nats/event   "
          f"(events were {np.exp(f['gain_model']):.1f}x more likely than under "
          f"the historical map)")


def run(args):
    """Trains one seed, then renders the chosen windows.

    Args:
        args: The parsed arguments of the run.

    Returns:
        0.
    """
    data = prepare_data(args)
    test_name, test_ds = data["splits"][0]
    if not len(test_ds):
        sys.exit("[ERROR] the test split is empty; widen --span or the regions.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(args.seeds.split(",")[0])
    print(f"\nTraining seed {seed} for the demo "
          f"(the published numbers use three)...")
    model = train_one_seed(seed, data["train"], data["val"], args, device).eval()

    scored, quiet = [], []
    for i, (rd, origin, actual) in enumerate(test_ds.samples):
        if len(actual) < args.min_demo_events:
            continue
        f = forecasts_for(model, test_ds, i, device, args)
        row = (i, f["gain_model"], f["n_events"], f["gain_baseline"])
        (scored if f["alpha"] else quiet).append(row)
    if not args.post_only:
        scored = scored + quiet
    if not scored:
        sys.exit("[ERROR] no window met --min-demo-events. Lower it.")
    scored.sort(key=lambda r: r[1])

    picks = []
    if "worst" in args.show:
        picks.append(("WORST window for the model", scored[0][0]))
    if "typical" in args.show:
        picks.append(("TYPICAL window (median gain)", scored[len(scored) // 2][0]))
    if "best" in args.show:
        picks.append(("BEST window for the model", scored[-1][0]))
    if "largest" in args.show:
        picks.append(("LARGEST window (most events)",
                      max(scored, key=lambda r: r[2])[0]))
    if args.date:
        want = np.datetime64(args.date)
        # Several regions share an origin date, so nearest-in-time alone picks
        # an arbitrary one. Among the closest, take the busiest -- which is the
        # region a reader naming a date is asking about.
        closest = min(abs(s[1] - want) for s in test_ds.samples)
        near = max((i for i, s in enumerate(test_ds.samples)
                    if abs(s[1] - want) == closest),
                   key=lambda i: len(test_ds.samples[i][2]))
        picks.append((f"NEAREST {args.date}", near))

    # Worst first, deliberately: the failure mode is the part of a sharpening
    # forecast a reader most needs to see.
    for title, i in picks:
        print(f"\n{'=' * 72}\n{title}\n{'=' * 72}", end="")
        show_window(model, test_ds, i, device, args)

    print(f"\n{'=' * 72}")
    print(f"{test_name}, windows with >= {args.min_demo_events} events:")
    for label, rows in (("post-mainshock", scored if args.post_only
                         else [r for r in scored if r not in quiet]),
                        ("quiet", quiet)):
        if not rows:
            continue
        g = np.array([r[1] for r in rows])
        b = np.array([r[3] for r in rows])
        print(f"  {label:<15} {len(rows):>4} windows   "
              f"model median {np.median(g):+.3f}   "
              f"baseline median {np.median(b):+.3f}   "
              f"model positive in {(g > 0).sum()}/{len(g)}")
    if quiet:
        print("\n  The baseline scores exactly zero in quiet windows: its rule "
              "declines to\n  act there, so it returns the historical map "
              "unchanged. The model does not\n  have that switch and keeps "
              "adjusting, which is part of where its margin\n  over the "
              "baseline comes from.")
    print("\n  Each map is scaled to its own maximum: the shading shows WHERE a")
    print("  forecast puts its probability, not how the four compare. The gains")
    print("  above are the comparison.")
    return 0


def main():
    """Parses `triggernet demo`'s flags and runs it.

    Returns:
        The exit status.
    """
    p = argparse.ArgumentParser(
        prog="triggernet demo", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(p)
    return run(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
