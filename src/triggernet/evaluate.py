"""Scoring a spatial forecast: information gain per earthquake.

Not a runnable script -- imported only.

A probability map is scored by the log-likelihood it assigns to the events that
actually occurred, and reported as **information gain per event** against a
reference forecast:

    IG = (log L(model) - log L(reference)) / n_events

The units are nats per earthquake. IG of 0.4 means each observed event was
`exp(0.4)`, about 1.5 times more likely under the model than under the
reference. This is the standard currency for comparing earthquake forecasts and
it has two properties that matter here.

It is **proper**: a forecast cannot improve its score by misrepresenting its own
uncertainty, unlike a thresholded classification metric.

It is **per event**, so a quiet window contributes little and a productive one
contributes a lot, automatically. A region-wide AUC treats an hour with no
earthquakes as an observation; this does not.

Confidence intervals are bootstrapped over **windows**, never over events.
Events inside one forecast window share a single map and a single realisation of
the seismicity that produced them, so resampling events would treat an aftershock
sequence as dozens of independent observations and produce an interval several
times too narrow.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class WindowScore:
    """One forecast window's outcome.

    Attributes:
        origin: Forecast origin.
        n_events: Events observed in the window.
        log_lik: Log-likelihood the forecast assigned them.
        reference_log_lik: Log-likelihood the reference assigned them.
        alpha: Weight the forecast put on recent seismicity, for diagnosis.
    """

    origin: object
    n_events: int
    log_lik: float
    reference_log_lik: float
    alpha: float = 0.0

    @property
    def gain(self):
        """Total log-likelihood gain over the reference for this window.

        Returns:
            The gain in nats, summed over the window's events.
        """
        return self.log_lik - self.reference_log_lik


def log_likelihood(pmap: np.ndarray, cells) -> float:
    """Log-likelihood a probability map assigns to observed events.

    Args:
        pmap: Probability map summing to 1.
        cells: Flat cell indices of the observed events.

    Returns:
        Summed log probability. Zero when no event occurred, which is the
        correct contribution of a window with nothing to explain.
    """
    if not len(cells):
        return 0.0
    return float(np.log(pmap.ravel()[np.asarray(cells, dtype=int)]).sum())


@dataclass
class ScoreSet:
    """Windows sharing a reference forecast, and the summary over them.

    Attributes:
        label: What this set of windows is, e.g. "post-mainshock".
        windows: The `WindowScore`s, in time order.
    """

    label: str
    windows: list = field(default_factory=list)

    @property
    def n_windows(self):
        """Windows in the set."""
        return len(self.windows)

    @property
    def n_events(self):
        """Events across every window -- the denominator of the gain."""
        return int(sum(w.n_events for w in self.windows))

    @property
    def information_gain(self):
        """Information gain per event over the reference.

        Returns:
            Nats per earthquake, or NaN if the set holds no events.
        """
        n = self.n_events
        if n == 0:
            return float("nan")
        return float(sum(w.gain for w in self.windows) / n)

    def bootstrap(self, n_boot=10000, seed=0):
        """Resamples windows to bound the information gain.

        Windows are the unit, not events: events within a window share a map
        and a realisation, so resampling them would understate the interval.

        Args:
            n_boot: Resamples to draw.
            seed: Seed for the resampling RNG.

        Returns:
            Dict with `ig`, `lo` and `hi` (the 95% interval), and `p_le_zero`,
            the share of resamples at or below zero. Every value is NaN when
            the set holds no events.
        """
        if self.n_events == 0 or not self.windows:
            return {"ig": float("nan"), "lo": float("nan"), "hi": float("nan"),
                    "p_le_zero": float("nan")}
        gains = np.array([w.gain for w in self.windows], dtype=np.float64)
        counts = np.array([w.n_events for w in self.windows], dtype=np.float64)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(gains), size=(n_boot, len(gains)))
        draws = gains[idx].sum(axis=1) / np.maximum(counts[idx].sum(axis=1), 1.0)
        return {"ig": self.information_gain,
                "lo": float(np.percentile(draws, 2.5)),
                "hi": float(np.percentile(draws, 97.5)),
                "p_le_zero": float((draws <= 0).mean())}

    def describe(self) -> str:
        """One line reporting the set and its interval.

        Returns:
            The label, window and event counts, information gain and its
            bootstrap interval.
        """
        b = self.bootstrap()
        return (f"{self.label:<22} {self.n_windows:>5} windows "
                f"{self.n_events:>6} events   IG/event {b['ig']:+.3f}   "
                f"95% CI [{b['lo']:+.3f}, {b['hi']:+.3f}]   "
                f"P(<=0) {b['p_le_zero']:.4f}")
