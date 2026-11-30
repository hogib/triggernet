r"""Write the forecast maps of a saved run, for figures and animations.

    triggernet export --run-dir runs/temporal \
        --start 2022-01-01 --end 2025-09-18 --step-days 1 \
        --out runs/temporal/maps_2022_2025.npz

For every region of the run and every origin from START (inclusive) to END
(exclusive) in steps of STEP-DAYS, three maps of where the next `forward_days`
of events will fall:

    p_long    the long-term map (smoothed seismicity before the origin)
    p_blend   the regime-switched blend of `ratemap`
    p_model   the model, the mean of the seeds' probability maps

Scoring origins are every `forward_days` days; these origins can be daily,
because every input is built from events strictly before the origin. A map is
written for every origin with at least `min_history` earlier events, whether or
not any event followed (`valid` marks them). The maps say where events will
fall if any do; they are not a probability that an event occurs.

The npz also holds the region geometry (centre, bounding box, support, held
out or not) and the catalogue's events of magnitude at least `min_mag` inside
any region from 30 days before START to `forward_days` after END, so a figure
can draw what happened. A provenance record is written beside it. Exits nonzero
when no map is written.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import torch

from triggernet import runio
from triggernet.baselines import RegimeSwitchedBlend, blend, smoothed_map
from triggernet.catalog import _read_catalog
from triggernet.dataset import RegionData, candidate_regions, split_regions
from triggernet.features import build_sample


def region_data(args):
    """The run's usable regions, rebuilt exactly as training built them.

    Args:
        args: The run's arguments.

    Returns:
        List of (RegionData, held_out) pairs.
    """
    held_centres = [tuple(float(v) for v in s.split(",")) for s in args.hold_out_regions]
    train, held = split_regions(candidate_regions(args.lats, args.lons, args.radius_km),
                                held_centres)
    out = []
    for regions, is_held in ((train, False), (held, True)):
        for r in regions:
            rd = RegionData(r, args.catalog_path, args.span, args.min_mag,
                            args.mainshock_mag, args.grid_size)
            if rd.usable():
                out.append((rd, is_held))
    return out


def region_maps(rd, origins, args, stats, models, device):
    """Every map of one region.

    Args:
        rd: The `RegionData`.
        origins: datetime64[D] origins.
        args: The run's arguments.
        stats: The training standardiser (mu, sd).
        models: List of (seed, model).
        device: Torch device.

    Returns:
        Dict of arrays over the origins: `valid`, `alpha`, `n_next` (events in
        the following window), `p_long`, `p_blend`, `p_model`.
    """
    n, s = len(origins), args.grid_size
    rule = RegimeSwitchedBlend(args.alpha, args.mainshock_mag, args.mainshock_days)
    rec = np.timedelta64(int(round(args.recent_days * 24)), "h")
    fwd = np.timedelta64(int(round(args.forward_days * 24)), "h")
    mu, sd = stats
    out = {"valid": np.zeros(n, bool), "alpha": np.zeros(n, np.float32),
           "n_next": np.zeros(n, np.int32)}
    for k in ("p_long", "p_blend", "p_model"):
        out[k] = np.full((n, s, s), np.nan, np.float32)
    xs, priors, idx = [], [], []
    for i, o in enumerate(origins.astype("datetime64[h]")):
        past = rd.times < o
        if past.sum() < args.min_history:
            continue
        long_map = smoothed_map(rd.cells[past], rd.spec, args.sigma)
        recent = rd.cells[past & (rd.times >= o - rec)]
        a = rule.alpha(o, rd.mainshock_times, n_recent=len(recent))
        out["valid"][i], out["alpha"][i] = True, a
        out["n_next"][i] = int(((rd.times >= o) & (rd.times < o + fwd)).sum())
        out["p_long"][i] = long_map
        out["p_blend"][i] = blend(long_map, smoothed_map(recent, rd.spec, args.sigma), a,
                                  rd.spec)
        x = build_sample(rd.spec, rd.times, rd.cells, rd.energies, rd.mainshock_times,
                         rd.mainshock_mags, o)
        xs.append((x - mu) / sd)
        priors.append(np.log(np.maximum(long_map, 1e-30)))
        idx.append(i)
    if not idx:
        return out
    support = torch.from_numpy(rd.spec.support.copy()).to(device)
    probs = np.zeros((len(idx), s, s), np.float64)
    with torch.no_grad():
        for b in range(0, len(idx), 512):
            x = torch.from_numpy(np.stack(xs[b:b + 512])).float().to(device)
            lp = torch.from_numpy(np.stack(priors[b:b + 512])).float().to(device)
            sup = support.expand(len(x), s, s)
            for _, m in models:
                probs[b:b + len(x)] += (m(x, lp, sup).exp().reshape(-1, s, s)
                                        .cpu().numpy())
    out["p_model"][idx] = (probs / len(models)).astype(np.float32)
    return out


def main():
    """Parses `triggernet export`'s flags and writes the maps.

    Returns:
        0, or 1 when no map was written.
    """
    p = argparse.ArgumentParser(prog="triggernet export", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--start", required=True, metavar="YYYY-MM-DD")
    p.add_argument("--end", required=True, metavar="YYYY-MM-DD")
    p.add_argument("--step-days", type=int, default=1)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args, stats, models = runio.load_run(a.run_dir, device)
    origins = np.arange(np.datetime64(a.start), np.datetime64(a.end),
                        np.timedelta64(a.step_days, "D"))
    regions = region_data(args)
    print(f"{len(regions)} regions, {len(origins)} origins, "
          f"{len(models)} seeds", flush=True)

    maps = []
    for k, (rd, held) in enumerate(regions, 1):
        maps.append(region_maps(rd, origins, args, stats, models, device))
        print(f"  [{k}/{len(regions)}] {rd.region.center}: "
              f"{int(maps[-1]['valid'].sum())} maps", flush=True)
    n_maps = int(sum(m["valid"].sum() for m in maps))
    if n_maps == 0:
        print("no map written: no origin had enough history", file=sys.stderr)
        return 1

    cat = _read_catalog(args.catalog_path)
    t0 = np.datetime64(a.start) - np.timedelta64(30, "D")
    t1 = np.datetime64(a.end) + np.timedelta64(int(np.ceil(args.forward_days)), "D")
    t = cat["dt"].to_numpy()
    keep = ((t >= t0) & (t < t1) & (cat["Magnitude"].to_numpy() >= args.min_mag)
            & np.isfinite(cat["Latitude"].to_numpy()))
    inside = np.zeros(len(cat), bool)
    lat, lon = cat["Latitude"].to_numpy(), cat["Longitude"].to_numpy()
    for rd, _ in regions:
        inside |= rd.region.mask(lat, lon)
    keep &= inside

    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        centers=np.array([rd.region.center for rd, _ in regions], np.float64),
        radius_km=np.float64(args.radius_km),
        bbox=np.array([rd.region.bbox for rd, _ in regions], np.float64),
        held_out=np.array([h for _, h in regions]),
        support=np.stack([rd.spec.support for rd, _ in regions]),
        origins=origins.astype("datetime64[D]").astype(str),
        forward_days=np.float64(args.forward_days),
        **{k: np.stack([m[k] for m in maps]) for k in maps[0]},
        ev_time=t[keep].astype("datetime64[s]").astype(str),
        ev_lat=lat[keep], ev_lon=lon[keep],
        ev_mag=cat["Magnitude"].to_numpy()[keep].astype(np.float64))
    tmp.replace(a.out)
    runio.write_json(a.out.with_suffix(".provenance.json"), {
        "tool": "triggernet export", "argv": sys.argv, "run_dir": str(a.run_dir),
        "run_provenance": json.loads((a.run_dir / "provenance.json").read_text()),
        "commit": runio.git_commit(), "versions": runio.versions(),
        "seeds": [seed for seed, _ in models], "maps_written": n_maps,
        "events_written": int(keep.sum()),
        "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
    print(f"wrote {a.out}: {n_maps} maps, {int(keep.sum())} events", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
