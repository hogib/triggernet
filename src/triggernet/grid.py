"""The spatial grid a forecast is defined over.

Not a runnable script -- imported only.

A forecast here is a probability map: how the next window's events are expected
to distribute across the cells of a region. This module defines those cells and
bins events into them.

The support matters. A disc-shaped region inscribed in a square grid leaves
corner cells the catalogue can never occupy, and a uniform reference that spends
probability on them is being handicapped rather than fairly beaten. Support is
therefore the union of cells whose centre lies inside the region and cells that
have ever recorded an event -- the second clause because a cell centred outside
a disc can still hold events near its edge, and a real event must never be
assigned zero probability.
"""
from dataclasses import dataclass

import numpy as np

from triggernet.catalog import Region, haversine_km


@dataclass(frozen=True)
class GridSpec:
    """A region divided into `size` x `size` cells.

    Attributes:
        region: The patch of crust being forecast.
        size: Cells per side.
        support: Boolean (size, size) mask of cells a forecast may place
            probability on.
    """

    region: Region
    size: int
    support: np.ndarray

    @property
    def n_cells(self):
        """Cells in the support.

        Returns:
            The count as an int.
        """
        return int(self.support.sum())

    def cell_size_km(self):
        """Approximate cell dimensions.

        Returns:
            Tuple of (north-south km, east-west km at the region's centre
            latitude).
        """
        lat0, lat1, lon0, lon1 = self.region.bbox
        mid = 0.5 * (lat0 + lat1)
        ns = haversine_km(lat0, lon0, np.array([lat1]), np.array([lon0]))[0] / self.size
        ew = haversine_km(mid, lon0, np.array([mid]), np.array([lon1]))[0] / self.size
        return float(ns), float(ew)


def cell_of(lats, lons, bbox, size):
    """Bins coordinates into grid cells.

    Args:
        lats: Event latitudes.
        lons: Event longitudes, same order.
        bbox: Extent (lat0, lat1, lon0, lon1) the grid spans.
        size: Cells per side.

    Returns:
        Flat cell indices, one per event, in `[0, size * size)`. Coordinates on
        the upper edge are clipped into the last cell rather than out of range.
    """
    lat0, lat1, lon0, lon1 = bbox
    i = np.clip(((np.asarray(lats) - lat0) / (lat1 - lat0) * size).astype(int),
                0, size - 1)
    j = np.clip(((np.asarray(lons) - lon0) / (lon1 - lon0) * size).astype(int),
                0, size - 1)
    return i * size + j


def build_grid(region: Region, size: int, lats=None, lons=None) -> GridSpec:
    """Builds the grid and its support for a region.

    Args:
        region: The patch of crust being forecast.
        size: Cells per side.
        lats: Latitudes of every event that will ever be scored, used to extend
            the support to cells the catalogue occupies. Optional for a box
            region, where every cell is already inside.
        lons: Matching longitudes.

    Returns:
        The `GridSpec`.
    """
    lat0, lat1, lon0, lon1 = region.bbox
    if region.center is None:
        support = np.ones((size, size), dtype=bool)
    else:
        cy = lat0 + (np.arange(size) + 0.5) * (lat1 - lat0) / size
        cx = lon0 + (np.arange(size) + 0.5) * (lon1 - lon0) / size
        yy, xx = np.meshgrid(cy, cx, indexing="ij")
        support = (haversine_km(region.center[0], region.center[1],
                                yy.ravel(), xx.ravel())
                   <= region.radius_km).reshape(size, size)
    if lats is not None and len(lats):
        occupied = np.zeros(size * size, dtype=bool)
        occupied[np.unique(cell_of(lats, lons, region.bbox, size))] = True
        support = support | occupied.reshape(size, size)
    return GridSpec(region=region, size=size, support=support)


def count_map(cells, size) -> np.ndarray:
    """Counts events per cell.

    Args:
        cells: Flat cell indices, from `cell_of`.
        size: Cells per side.

    Returns:
        float (size, size) array of counts.
    """
    return (np.bincount(np.asarray(cells, dtype=int), minlength=size * size)
            .astype(np.float64).reshape(size, size))
