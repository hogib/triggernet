"""Samples pooled across regions, and the splits that keep them honest.

Not a runnable script -- imported only.

A sample is one (region, origin) pair: the input stack built from events before
the origin, the long-term map at that origin, and the cells of the events that
fell in the window after it.

**Pooling across regions is the point.** A single 150 km disc yields ~10^3
events over eighteen years, which is what defeated the earlier attempts in this
family of projects. Twenty regions yield ~10^4, and a fully convolutional model
applies the same kernel to all of them. That is the only reason a learned model
is worth attempting here at all.

**Two splits, and they answer different questions.**

*Temporal* holds out the later years. It asks whether the kernel learned from
the past forecasts the future -- the operational question.

*Regional* holds out whole regions. It asks whether the kernel is a property of
seismicity or of the particular crust it was fitted to. A model that passes the
temporal split and fails this one has memorised where the faults are, which the
long-term map already supplies for free.

Held-out regions are kept at least `MIN_SEPARATION_KM` from every training
region so a single aftershock sequence cannot appear on both sides.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from triggernet.baselines import smoothed_map
from triggernet.catalog import (haversine_km, load_aegean_events,
                                load_aegean_events_with_location)
from triggernet.features import build_sample
from triggernet.grid import build_grid, cell_of

# Two regions closer than this may share an aftershock sequence, which would put
# the same earthquakes on both sides of a regional split.
MIN_SEPARATION_KM = 400.0
# A region below these counts cannot support a map or a regime.
MIN_EVENTS = 300
MIN_MAINSHOCKS = 3


class RegionData:
    """One region's catalogue, grid and precomputed long-term maps.

    Attributes:
        region: The `Region`.
        spec: Its `GridSpec`.
        times, cells, energies: The map-building events.
        mainshock_times, mainshock_mags: Events that open the regime.
    """

    def __init__(self, region, catalog_path, span, min_mag, mainshock_mag,
                 grid_size):
        """Loads and grids one region.

        Args:
            region: The `Region` to load.
            catalog_path: Catalogue CSV.
            span: (start, end) strings bounding the archive.
            min_mag: Completeness threshold of the map-building events.
            mainshock_mag: Magnitude that opens the post-mainshock regime.
            grid_size: Cells per side.
        """
        lo, hi = np.datetime64(span[0]), np.datetime64(span[1])
        t, mags, lats, lons = load_aegean_events_with_location(
            catalog_path, min_mag, region=region)
        keep = (t >= lo) & (t <= hi)
        self.times, lats, lons = t[keep], lats[keep], lons[keep]
        self.magnitudes = mags[keep]
        self.energies = 10.0 ** (1.5 * self.magnitudes)
        self.region = region
        self.spec = build_grid(region, grid_size, lats, lons)
        self.cells = cell_of(lats, lons, region.bbox, grid_size)

        mt = load_aegean_events(catalog_path, mainshock_mag, region=region)
        self.mainshock_times = mt[(mt >= lo) & (mt <= hi)]
        # Magnitudes of the mainshocks, matched by time.
        big = self.magnitudes >= mainshock_mag
        self.mainshock_mags = self.magnitudes[big]
        if len(self.mainshock_mags) != len(self.mainshock_times):
            # The two loaders can disagree at the completeness boundary; fall
            # back to the threshold itself rather than mismatching arrays.
            self.mainshock_mags = np.full(len(self.mainshock_times), mainshock_mag)

    def usable(self):
        """Whether this region can support the measurement.

        Returns:
            True if it has enough events and enough mainshocks.
        """
        return (len(self.times) >= MIN_EVENTS
                and len(self.mainshock_times) >= MIN_MAINSHOCKS)


def candidate_regions(lats, lons, radius_km):
    """Builds disc regions on a grid of centres.

    Args:
        lats: Centre latitudes.
        lons: Centre longitudes.
        radius_km: Disc radius.

    Returns:
        List of `Region`s.
    """
    from triggernet.catalog import Region
    return [Region.from_flags(radius=(la, lo, radius_km))
            for la in lats for lo in lons]


def split_regions(regions, held_out_centres):
    """Separates regions into training and held-out sets.

    Args:
        regions: Every candidate `Region`.
        held_out_centres: (lat, lon) pairs to hold out.

    Returns:
        Tuple of (train, test) region lists. Any training region within
        `MIN_SEPARATION_KM` of a held-out one is dropped from both, so no
        aftershock sequence spans the split.
    """
    held, train = [], []
    for r in regions:
        if any(abs(r.center[0] - la) < 1e-6 and abs(r.center[1] - lo) < 1e-6
               for la, lo in held_out_centres):
            held.append(r)
    for r in regions:
        if r in held:
            continue
        near = any(haversine_km(r.center[0], r.center[1],
                                np.array([h.center[0]]), np.array([h.center[1]]))[0]
                   < MIN_SEPARATION_KM for h in held)
        if not near:
            train.append(r)
    return train, held


class WindowDataset(Dataset):
    """(region, origin) samples with their targets.

    Samples with no events in the forward window are dropped: a forecast of
    where events will fall has nothing to be scored on when none occur, and
    including them would weight the loss by how quiet a window was rather than
    by how well it was placed.
    """

    def __init__(self, region_data, span, forward_days, sigma, min_history,
                 stats=None, date_range=None):
        """Builds the samples.

        Args:
            region_data: Iterable of `RegionData`.
            span: (start, end) strings bounding the origins considered.
            forward_days: Length of the window each forecast covers.
            sigma: Smoothing kernel width in cells.
            min_history: Events required before an origin is used.
            stats: Optional (mu, sd) from the training split. Val and test
                must be given the training statistics.
            date_range: Optional (start, end) datetime64 bounds restricting
                which origins are kept, for the temporal split.
        """
        self.samples = []
        self.sigma = sigma
        fwd = np.timedelta64(int(round(forward_days * 24)), "h")
        for rd in region_data:
            for origin in pd.date_range(span[0], span[1],
                                        freq=f"{int(forward_days)}D"):
                o = origin.to_datetime64()
                if date_range is not None and not (date_range[0] <= o < date_range[1]):
                    continue
                past = rd.times < o
                if past.sum() < min_history:
                    continue
                future = (rd.times >= o) & (rd.times < o + fwd)
                if not future.any():
                    continue
                self.samples.append((rd, o, rd.cells[future]))
        self.stats = stats

    def raw_inputs(self):
        """Every sample's unstandardised input stack.

        Returns:
            Generator of `build_sample` outputs, for fitting the standardiser.
        """
        for rd, o, _ in self.samples:
            yield build_sample(rd.spec, rd.times, rd.cells, rd.energies,
                               rd.mainshock_times, rd.mainshock_mags, o)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """Returns one sample.

        Args:
            idx: Index into the samples.

        Returns:
            Dict with `x` (standardised inputs), `log_prior` (log of the
            long-term map), `support`, `cells` (observed event cells) and
            `n_events`.
        """
        rd, o, target_cells = self.samples[idx]
        x = build_sample(rd.spec, rd.times, rd.cells, rd.energies,
                         rd.mainshock_times, rd.mainshock_mags, o)
        if self.stats is not None:
            mu, sd = self.stats
            x = (x - mu) / sd
        prior = smoothed_map(rd.cells[rd.times < o], rd.spec, self.sigma)
        # Clamped rather than logged raw: the prior is exactly zero outside the
        # support, and -inf entries produce NaN gradients through log_softmax
        # even though those cells are masked. The mask, not the value, is what
        # excludes them.
        log_prior = np.log(np.maximum(prior, 1e-30))
        return {"x": torch.from_numpy(np.ascontiguousarray(x)).float(),
                "log_prior": torch.from_numpy(log_prior).float(),
                "support": torch.from_numpy(rd.spec.support.copy()),
                "cells": torch.from_numpy(np.asarray(target_cells, dtype=np.int64)),
                "n_events": len(target_cells)}


def collate(batch):
    """Pads variable event counts into a batch.

    Args:
        batch: List of `WindowDataset.__getitem__` outputs.

    Returns:
        Dict of batched tensors, with `cells` padded and `n_events` recording
        how many entries of each row are real.
    """
    n = torch.tensor([b["n_events"] for b in batch], dtype=torch.long)
    width = max(int(n.max()), 1)
    cells = torch.zeros(len(batch), width, dtype=torch.long)
    for i, b in enumerate(batch):
        cells[i, :b["n_events"]] = b["cells"]
    return {"x": torch.stack([b["x"] for b in batch]),
            "log_prior": torch.stack([b["log_prior"] for b in batch]),
            "support": torch.stack([b["support"] for b in batch]),
            "cells": cells, "n_events": n}
