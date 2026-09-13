"""The baselines a learned kernel has to beat.

Not a runnable script -- imported only.

Vendored from `ratemap`, where these are measured. The numbers this repo is
trying to improve on, over the Turkish catalogue 2007-2025:

    long-term map vs uniform          IG/event  +0.481
    regime-switched blend, post       IG/event  +0.402
    regime-switched blend, quiet      IG/event  -0.026

The long-term map is the reference every result is reported against. The
regime-switched blend is the bar: a two-state rule with no fitted parameters,
worth +0.40 nats per earthquake in the fifth of windows where it acts, and
harmful outside them.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

from triggernet.grid import GridSpec, count_map

# Probability floor per supported cell. A forecast that assigns zero to a cell
# scores negative infinity the moment an earthquake occurs there, which is a
# statement no honest forecast should make.
EPS = 1e-6


def normalise(values: np.ndarray, spec: GridSpec) -> np.ndarray:
    """Turns a non-negative map into a probability map over the support.

    Args:
        values: Non-negative (size, size) array.
        spec: The grid, whose support defines where probability may go.

    Returns:
        (size, size) array summing to 1, zero outside the support and never
        exactly zero inside it.
    """
    masked = np.where(spec.support, values, 0.0) + EPS * spec.support
    return masked / masked.sum()


def uniform_map(spec: GridSpec) -> np.ndarray:
    """The reference forecast: every supported cell equally likely.

    Args:
        spec: The grid.

    Returns:
        The uniform probability map.
    """
    return normalise(spec.support.astype(np.float64), spec)


def smoothed_map(cells, spec: GridSpec, sigma: float) -> np.ndarray:
    """A Gaussian-smoothed density of the events given.

    Args:
        cells: Flat cell indices of the events to smooth.
        spec: The grid.
        sigma: Kernel width in cells.

    Returns:
        The probability map. With no events it is uniform, which is why callers
        blending it must check first -- mixing uniform into a long-term map
        destroys information rather than adding none. `RegimeSwitchedBlend`
        does that check.
    """
    if not len(cells):
        return uniform_map(spec)
    return normalise(gaussian_filter(count_map(cells, spec.size), sigma), spec)


def blend(long_term: np.ndarray, recent: np.ndarray, alpha: float,
          spec: GridSpec = None) -> np.ndarray:
    """Mixes the long-term and recent maps.

    A convex combination of two probability maps is already one: it sums to 1
    and is positive wherever both inputs are. So this does not re-normalise,
    which would apply the epsilon floor a second time and leave `alpha=0`
    slightly different from the long-term map it is supposed to equal.

    Args:
        long_term: The long-term probability map.
        recent: The recent probability map.
        alpha: Weight on `recent`, in [0, 1]. Zero is the long-term map exactly.
        spec: Unused; accepted so callers can pass the grid uniformly.

    Returns:
        The blended probability map.
    """
    return (1.0 - alpha) * long_term + alpha * recent


class RegimeSwitchedBlend:
    """The baseline a learned model has to beat.

    Recent seismicity is informative about where the next events fall only
    after a large event. In quiet periods it is noise, and weighting it makes
    the forecast worse. So the rule is one switch:

        alpha = alpha_post   if an M >= mainshock_mag event occurred within
                                mainshock_days of the origin
        alpha = 0            otherwise

    It has no fitted parameters beyond the three constants below, which is the
    point -- it is cheap, reproducible, and it captures most of the available
    conditional signal.
    """

    def __init__(self, alpha_post=0.5, mainshock_mag=4.5, mainshock_days=30.0):
        """Initializes the rule.

        Args:
            alpha_post: Weight on the recent map inside the post-mainshock
                regime.
            mainshock_mag: Magnitude that opens the regime.
            mainshock_days: How long the regime stays open after such an event.
        """
        self.alpha_post = alpha_post
        self.mainshock_mag = mainshock_mag
        self.mainshock_days = mainshock_days

    def alpha(self, origin, mainshock_times, n_recent=1) -> float:
        """The weight this rule puts on the recent map at one origin.

        Args:
            origin: Forecast origin as datetime64.
            mainshock_times: Sorted times of events at or above
                `mainshock_mag`.
            n_recent: Events available to build the recent map from. With none
                the recent map is uniform, and blending uniform into the
                long-term map destroys information -- so the rule adds nothing
                rather than adding noise.

        Returns:
            `alpha_post` inside the regime with recent events to use, else 0.0.
        """
        if not len(mainshock_times) or n_recent == 0:
            return 0.0
        window = np.timedelta64(int(round(self.mainshock_days * 24)), "h")
        recent = ((mainshock_times < origin)
                  & (mainshock_times >= origin - window)).any()
        return self.alpha_post if recent else 0.0

    def map_for(self, origin, mainshock_times, long_term, recent, spec,
                n_recent=1):
        """The forecast this rule makes at one origin.

        Args:
            origin: Forecast origin as datetime64.
            mainshock_times: Sorted times of qualifying mainshocks.
            long_term: The long-term probability map.
            recent: The recent probability map.
            spec: The grid.
            n_recent: Events the recent map was built from.

        Returns:
            Tuple of (probability map, alpha used).
        """
        a = self.alpha(origin, mainshock_times, n_recent)
        return blend(long_term, recent, a, spec), a
