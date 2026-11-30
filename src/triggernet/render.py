r"""Animations of an exported run: how the forecast changes as time advances.

    uv run --extra viz triggernet render national --maps runs/temporal/maps.npz \
        --out runs/temporal/national.mp4
    uv run --extra viz triggernet render region --maps runs/temporal/maps.npz \
        --center 37,36 --start 2023-01-09 --end 2023-04-03 \
        --out runs/temporal/kahramanmaras.mp4

One frame per origin in the maps (`triggernet export`). Each frame shows the
forecast made at that origin and, as open circles, the events of the following
`forward_days`: the window the forecast is judged on.

**national**: every region on one map, coloured by the model's map divided by
the long-term map ("times the usual share"). The ratio is drawn because each
region's maps share out 100% inside that region, so raw probabilities are not
comparable between regions, while a ratio is. Where discs overlap, a point takes
the region whose centre is nearest. A strip below counts the events per day.

**region**: one region, two panels -- the model's map (where the next events are
expected) and the same ratio.

Neither is a probability that an earthquake occurs: the maps say where events
will fall if any do. Map layers come from basemap/ (scripts/fetch_basemap.sh):
Natural Earth coastline, borders and lakes, and the GEM Global Active Faults.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import animation  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402

from triggernet.catalog import haversine_km  # noqa: E402

EXTENT = (25.0, 45.5, 35.0, 42.6)          # lon0, lon1, lat0, lat1
PIXEL_DEG = 0.04
LOG2_CLIP = 3.0                            # colour scale 1/8x .. 8x
# Diverging: the blue arm of the reference palette's sequential ramp, a neutral
# gray midpoint, and a red arm of matching lightness steps.
DIVERGING = LinearSegmentedColormap.from_list(
    "lift", ["#0f4a96", "#519ced", "#cce3fd", "#efefef", "#fbd3d3", "#ec4647", "#8c1517"])
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "where", ["#f7fbff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
INK, INK2, LAND, SEA, FAULT = "#191919", "#666666", "#f7f7f7", "#ffffff", "#3c3c3c"


def _lines(geom):
    t = geom["type"]
    if t == "LineString":
        return [geom["coordinates"]]
    if t == "MultiLineString":
        return geom["coordinates"]
    if t == "Polygon":
        return geom["coordinates"]
    if t == "MultiPolygon":
        return [ring for poly in geom["coordinates"] for ring in poly]
    return []


def load_layer(path, extent=EXTENT, pad=1.0):
    """Line or ring coordinates of a GeoJSON file, cut to near the extent.

    Args:
        path: GeoJSON file.
        extent: (lon0, lon1, lat0, lat1).
        pad: Degrees of slack around the extent.

    Returns:
        List of (n, 2) arrays of lon, lat.
    """
    lon0, lon1, lat0, lat1 = extent
    out = []
    for f in json.loads(Path(path).read_text())["features"]:
        if not f.get("geometry"):
            continue
        for c in _lines(f["geometry"]):
            a = np.asarray(c, dtype=float)[:, :2]
            if ((a[:, 0] > lon0 - pad) & (a[:, 0] < lon1 + pad)
                    & (a[:, 1] > lat0 - pad) & (a[:, 1] < lat1 + pad)).any():
                out.append(a)
    return out


class Basemap:
    """The fixed map layers, read once."""

    def __init__(self, basemap_dir: Path):
        d = Path(basemap_dir)
        need = ["ne_10m_land.geojson", "ne_10m_lakes.geojson", "ne_10m_coastline.geojson",
                "ne_10m_admin_0_boundary_lines_land.geojson",
                "gem_active_faults_harmonized.geojson"]
        missing = [n for n in need if not (d / n).exists()]
        if missing:
            sys.exit(f"[ERROR] {d} lacks {missing}; run scripts/fetch_basemap.sh")
        self.land = load_layer(d / need[0])
        self.lakes = load_layer(d / need[1])
        self.coast = load_layer(d / need[2])
        self.borders = load_layer(d / need[3])
        self.faults = load_layer(d / need[4])

    def draw_under(self, ax):
        ax.set_facecolor(SEA)
        ax.add_collection(PolyCollection(self.land, facecolor=LAND, edgecolor="none",
                                         zorder=0))

    def draw_over(self, ax):
        ax.add_collection(PolyCollection(self.lakes, facecolor=SEA, edgecolor=INK2,
                                         linewidth=0.3, zorder=3))
        ax.add_collection(LineCollection(self.coast, colors=INK2, linewidths=0.4, zorder=3))
        ax.add_collection(LineCollection(self.borders, colors=INK2, linewidths=0.4,
                                         linestyles=(0, (3, 2)), zorder=3))
        ax.add_collection(LineCollection(self.faults, colors=FAULT, linewidths=0.6,
                                         alpha=0.75, zorder=4))


def mosaic_index(m, extent=EXTENT, step=PIXEL_DEG, regions=None):
    """For each pixel of a lon/lat raster, the region and cell it shows.

    Args:
        m: The exported maps (npz).
        extent: (lon0, lon1, lat0, lat1) of the raster.
        step: Pixel size in degrees.
        regions: Optional subset of region indices.

    Returns:
        Tuple of (region index, row, column, inside mask), each (ny, nx), and
        the raster's (lon centres, lat centres).
    """
    lon0, lon1, lat0, lat1 = extent
    lons = np.arange(lon0 + step / 2, lon1, step)
    lats = np.arange(lat0 + step / 2, lat1, step)
    gx, gy = np.meshgrid(lons, lats)
    best = np.full(gx.shape, np.inf)
    rr = np.full(gx.shape, -1)
    ii = np.zeros(gx.shape, int)
    jj = np.zeros(gx.shape, int)
    size = m["support"].shape[1]
    radius = float(m["radius_km"])
    for r in (range(len(m["centers"])) if regions is None else regions):
        la, lo = m["centers"][r]
        d = haversine_km(la, lo, gy.ravel(), gx.ravel()).reshape(gx.shape)
        b0, b1, c0, c1 = m["bbox"][r]
        i = np.clip(((gy - b0) / (b1 - b0) * size).astype(int), 0, size - 1)
        j = np.clip(((gx - c0) / (c1 - c0) * size).astype(int), 0, size - 1)
        ok = (d <= radius) & m["support"][r][i, j] & (d < best)
        best[ok], rr[ok], ii[ok], jj[ok] = d[ok], r, i[ok], j[ok]
    return rr, ii, jj, rr >= 0, lons, lats


def lift_log2(m):
    """log2 of the model's map over the long-term map, clipped.

    Args:
        m: The exported maps.

    Returns:
        (regions, origins, size, size) float32, NaN where no map exists.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.log2(m["p_model"] / m["p_long"])
    return np.clip(v, -LOG2_CLIP, LOG2_CLIP).astype(np.float32)


def event_sizes(mag):
    return 6.0 * 2.2 ** (np.asarray(mag) - 3.0)


def lift_colorbar(fig, ax, im, fraction=0.025, cax=None):
    if cax is not None:
        cb = fig.colorbar(im, cax=cax)
    else:
        cb = fig.colorbar(im, ax=ax, fraction=fraction, pad=0.01)
    ticks = np.arange(-LOG2_CLIP, LOG2_CLIP + 1)
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{2 ** t:g}×" if t >= 0 else f"1/{2 ** -t:g}×" for t in ticks])
    cb.set_label("model ÷ long-term map", color=INK2, fontsize=8)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    cb.outline.set_visible(False)
    return cb


def window_events(m, ev_t, t, fwd):
    sel = (ev_t >= t) & (ev_t < t + fwd)
    return sel


def render_national(m, base, out, fps, dpi, still=None):
    lift = lift_log2(m)
    rr, ii, jj, inside, lons, lats = mosaic_index(m)
    origins = m["origins"].astype("datetime64[D]")
    ev_t = m["ev_time"].astype("datetime64[s]")
    fwd = np.timedelta64(int(round(float(m["forward_days"]) * 86400)), "s")

    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi, facecolor="white")
    ax = fig.add_axes([0.02, 0.24, 0.86, 0.65])
    axs = fig.add_axes([0.06, 0.05, 0.80, 0.10])
    cax = fig.add_axes([0.89, 0.36, 0.012, 0.42])
    lon0, lon1, lat0, lat1 = EXTENT
    base.draw_under(ax)
    im = ax.imshow(np.full(rr.shape, np.nan), origin="lower", extent=(lon0, lon1, lat0, lat1),
                   cmap=DIVERGING, norm=Normalize(-LOG2_CLIP, LOG2_CLIP), alpha=0.9,
                   interpolation="nearest", zorder=1)
    base.draw_over(ax)
    for (la, lo), held in zip(m["centers"], m["held_out"]):
        th = np.linspace(0, 2 * np.pi, 200)
        dlat = float(m["radius_km"]) / 111.195
        ax.plot(lo + dlat / np.cos(np.radians(la)) * np.cos(th), la + dlat * np.sin(th),
                color=INK2, lw=0.3, ls=":" if held else "-", alpha=0.5, zorder=2)
    past = ax.scatter([], [], s=4, color="#7a7a7a", linewidths=0, zorder=4.5)
    sc = ax.scatter([], [], s=[], facecolors="none", edgecolors=INK, linewidths=0.7, zorder=5)
    big = ax.scatter([], [], s=[], facecolors="none", edgecolors=INK, linewidths=1.6, zorder=6)
    labels = [ax.text(0, 0, "", fontsize=8, color=INK, zorder=7) for _ in range(4)]
    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.set_aspect(1 / np.cos(np.radians(0.5 * (lat0 + lat1))))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    title = fig.text(0.03, 0.955, "", fontsize=13, color=INK)
    lift_colorbar(fig, None, im, cax=cax)
    fig.text(0.03, 0.918, "Where triggernet expects next week's earthquakes, compared with "
             "the long-term map (red: more than usual, blue: less)", fontsize=9.5, color=INK2)
    fig.text(0.03, 0.198, "gray dots: M≥3 events of the past 7 days (what the model saw)   "
             "circles: M≥3 events of the next 7 days (thick: M≥5)   "
             "faded: squares holding less than an even share of the forecast", fontsize=7.5,
             color=INK2)
    fig.text(0.03, 0.180, "lines: GEM active faults   the maps say where events fall if any "
             "do; they are not a probability that an earthquake occurs", fontsize=7.5,
             color=INK2)

    days = np.arange(origins[0], origins[-1] + np.timedelta64(1, "D"))
    counts = np.histogram(ev_t.astype("datetime64[D]").astype(np.int64),
                          bins=np.append(days, days[-1] + np.timedelta64(1, "D")).astype(np.int64))[0]
    axs.bar(days.astype("datetime64[D]").astype("O"), np.maximum(counts, 0.8), width=1.0,
            color="#9c9c9c", linewidth=0)
    axs.set_yscale("log")
    axs.set_ylabel("events/day", fontsize=7, color=INK2)
    axs.tick_params(labelsize=7, colors=INK2)
    for s in ("top", "right"):
        axs.spines[s].set_visible(False)
    span = axs.axvspan(origins[0].astype("O"), (origins[0] + np.timedelta64(7, "D")).astype("O"),
                       color="#ec4647", alpha=0.25, lw=0)

    vals = np.full(rr.shape, np.nan, np.float32)
    alph = np.zeros(rr.shape, np.float32)
    nsup = m["support"].reshape(len(m["support"]), -1).sum(axis=1)
    r_in, i_in, j_in = rr[inside], ii[inside], jj[inside]

    def frame(k):
        t = origins[k]
        vals[inside] = lift[r_in, k, i_in, j_in]
        # A square's opacity follows the share of the forecast it holds: full at
        # an even share (1 / supported cells) and above, fading below it, so
        # ratios between two near-empty maps do not dominate the picture.
        share = m["p_model"][r_in, k, i_in, j_in] * nsup[r_in]
        alph[inside] = np.clip(np.sqrt(np.nan_to_num(share)), 0.08, 1.0) * 0.92
        im.set_data(vals)
        im.set_alpha(alph)
        sel = window_events(m, ev_t, t.astype("datetime64[s]"), fwd)
        pw = window_events(m, ev_t, t.astype("datetime64[s]") - fwd, fwd)
        past.set_offsets(np.c_[m["ev_lon"][pw], m["ev_lat"][pw]] if pw.any()
                         else np.empty((0, 2)))
        mags = m["ev_mag"][sel]
        xy = np.c_[m["ev_lon"][sel], m["ev_lat"][sel]]
        sc.set_offsets(xy if len(xy) else np.empty((0, 2)))
        sc.set_sizes(event_sizes(mags))
        b = mags >= 5.0
        big.set_offsets(xy[b] if b.any() else np.empty((0, 2)))
        big.set_sizes(event_sizes(mags[b]))
        order = np.argsort(-mags[b])[:len(labels)]
        for lab, q in zip(labels, range(len(labels))):
            if q < len(order):
                x, y = xy[b][order[q]]
                lab.set_position((x + 0.12, y + 0.08))
                lab.set_text(f"M{mags[b][order[q]]:.1f}")
            else:
                lab.set_text("")
        title.set_text(f"Week from {t}   ·   {int(sel.sum())} events")
        span.set_x(mdates.date2num(t.astype("O")))
        span.set_width(7)
        return [im, past, sc, big, title, span, *labels]

    write(fig, frame, len(origins), out, fps, dpi, still, origins)


def render_region(m, base, out, center, start, end, fps, dpi, still=None):
    r = int(np.argmin([haversine_km(center[0], center[1], np.array([la]), np.array([lo]))[0]
                       for la, lo in m["centers"]]))
    origins = m["origins"].astype("datetime64[D]")
    keep = np.flatnonzero((origins >= np.datetime64(start)) & (origins < np.datetime64(end))
                          & m["valid"][r])
    if not len(keep):
        sys.exit("[ERROR] no map of that region in that period")
    lift = lift_log2(m)[r]
    b0, b1, c0, c1 = m["bbox"][r]
    sup = m["support"][r]
    ev_t = m["ev_time"].astype("datetime64[s]")
    fwd = np.timedelta64(int(round(float(m["forward_days"]) * 86400)), "s")
    la, lo = m["centers"][r]
    inreg = haversine_km(la, lo, m["ev_lat"], m["ev_lon"]) <= float(m["radius_km"])

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.2), dpi=dpi, facecolor="white")
    fig.subplots_adjust(left=0.03, right=0.95, top=0.86, bottom=0.08, wspace=0.18)
    pm = m["p_model"][r][keep]
    vmax = float(np.nanpercentile(pm[:, sup], 99.5))
    ims, scs, pasts = [], [], []
    for ax, (cmap, norm, name) in zip(axes, [
            (SEQUENTIAL, Normalize(0, vmax), "Where the model expects the next week's events"),
            (DIVERGING, Normalize(-LOG2_CLIP, LOG2_CLIP), "Model ÷ long-term map")]):
        base.draw_under(ax)
        ims.append(ax.imshow(np.full(sup.shape, np.nan), origin="lower",
                             extent=(c0, c1, b0, b1), cmap=cmap, norm=norm, alpha=0.9,
                             interpolation="nearest", zorder=1))
        base.draw_over(ax)
        th = np.linspace(0, 2 * np.pi, 200)
        dlat = float(m["radius_km"]) / 111.195
        ax.plot(lo + dlat / np.cos(np.radians(la)) * np.cos(th), la + dlat * np.sin(th),
                color=INK2, lw=0.6, zorder=2)
        pasts.append(ax.scatter([], [], s=5, color="#7a7a7a", linewidths=0, zorder=4.5))
        scs.append(ax.scatter([], [], s=[], facecolors="none", edgecolors=INK,
                              linewidths=0.7, zorder=5))
        ax.set_xlim(c0, c1)
        ax.set_ylim(b0, b1)
        ax.set_aspect(1 / np.cos(np.radians(la)))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, fontsize=10, color=INK2, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(ims[0], ax=axes[0], fraction=0.04, pad=0.01)
    cb.set_label("share of next week's events per cell", fontsize=8, color=INK2)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    cb.outline.set_visible(False)
    lift_colorbar(fig, axes[1], ims[1], fraction=0.04)
    title = fig.suptitle("", x=0.03, ha="left", fontsize=12, color=INK)
    fig.text(0.03, 0.03, f"Region centred {la:.0f}°N {lo:.0f}°E, 150 km radius   "
             "gray dots: M≥3 events of the past 7 days   circles: M≥3 events of the next 7 days"
             "   lines: GEM active faults",
             fontsize=7.5, color=INK2)

    def frame(q):
        k = keep[q]
        t = origins[k]
        a = np.where(sup, m["p_model"][r][k], np.nan)
        b = np.where(sup, lift[k], np.nan)
        ims[0].set_data(a)
        ims[1].set_data(b)
        sel = window_events(m, ev_t, t.astype("datetime64[s]"), fwd) & inreg
        xy = np.c_[m["ev_lon"][sel], m["ev_lat"][sel]]
        pw = window_events(m, ev_t, t.astype("datetime64[s]") - fwd, fwd) & inreg
        for s in pasts:
            s.set_offsets(np.c_[m["ev_lon"][pw], m["ev_lat"][pw]] if pw.any()
                          else np.empty((0, 2)))
        for s in scs:
            s.set_offsets(xy if len(xy) else np.empty((0, 2)))
            s.set_sizes(event_sizes(m["ev_mag"][sel]))
        title.set_text(f"Week from {t}   ·   {int(sel.sum())} events")
        return [*ims, *pasts, *scs, title]

    write(fig, frame, len(keep), out, fps, dpi, still, origins[keep])


def write(fig, frame, n, out, fps, dpi, still=None, dates=None):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if still is not None:
        hit = np.flatnonzero(dates == np.datetime64(still))
        if not len(hit):
            sys.exit(f"[ERROR] no frame on {still}")
        frame(int(hit[0]))
        fig.savefig(out, dpi=dpi, facecolor="white")
        print(f"wrote {out}", flush=True)
        return
    tmp = out.with_name(out.stem + ".tmp" + out.suffix)
    w = animation.FFMpegWriter(fps=fps, codec="libx264", bitrate=-1,
                               extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    with w.saving(fig, str(tmp), dpi):
        for k in range(n):
            frame(k)
            w.grab_frame()
            if k % 50 == 0 or k == n - 1:
                print(f"  frame {k + 1}/{n}", flush=True)
    tmp.replace(out)
    print(f"wrote {out}", flush=True)


def main():
    p = argparse.ArgumentParser(prog="triggernet render", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["national", "region"])
    p.add_argument("--maps", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--basemap", type=Path, default=Path("basemap"))
    p.add_argument("--center", default=None, metavar="LAT,LON",
                   help="region: the region whose centre is nearest this point")
    p.add_argument("--start", default=None, metavar="YYYY-MM-DD")
    p.add_argument("--end", default=None, metavar="YYYY-MM-DD")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--still", default=None, metavar="YYYY-MM-DD",
                   help="write the one frame of this origin as an image (--out .png/.pdf)")
    a = p.parse_args()
    m = dict(np.load(a.maps))
    base = Basemap(a.basemap)
    if a.what == "national":
        render_national(m, base, a.out, a.fps, a.dpi, a.still)
    else:
        if not (a.center and a.start and a.end):
            sys.exit("[ERROR] region needs --center, --start and --end")
        c = tuple(float(v) for v in a.center.split(","))
        render_region(m, base, a.out, c, a.start, a.end, a.fps, a.dpi, a.still)
    return 0


if __name__ == "__main__":
    sys.exit(main())
