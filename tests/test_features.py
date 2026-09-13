"""The input stack, and the boundary it must not cross."""
import numpy as np
import pandas as pd
import pytest

from triggernet.catalog import Region
from triggernet.features import (COUNT_LOOKBACKS, MAX_QUIET_DAYS, N_CHANNELS,
                                 build_sample, channel_names,
                                 fit_standardiser, standardise)
from triggernet.grid import build_grid, cell_of

REGION = Region(bbox=(40.0, 42.0, 28.0, 30.0))
SPEC = build_grid(REGION, 8)


def sample_at(times, cells, mags, origin):
    return build_sample(SPEC, times, cells, 10.0 ** (1.5 * mags),
                        np.array([], dtype="datetime64[ns]"), np.array([]),
                        origin)


def test_channel_names_match_the_stack_width():
    assert len(channel_names()) == N_CHANNELS
    t = np.array([np.datetime64("2020-01-01")])
    s = sample_at(t, np.array([0]), np.array([4.0]), np.datetime64("2020-06-01"))
    assert s.shape == (N_CHANNELS, 8, 8)


# The event-derived channels; the two regime planes are constant and non-zero
# regardless of the catalogue, so they cannot witness a leak.
N_EVENT_CHANNELS = N_CHANNELS - 2


def test_no_channel_sees_an_event_at_or_after_the_origin():
    """The forecast origin is the boundary. An event at the origin belongs to
    the window being predicted, not to the history."""
    o = np.datetime64("2020-06-01")
    before = np.array([o - np.timedelta64(1, "h")])
    at_origin = np.array([o])
    after = np.array([o + np.timedelta64(1, "h")])
    cells, mags = np.array([9]), np.array([4.0])
    ev = lambda times: sample_at(times, cells, mags, o)[:N_EVENT_CHANNELS].sum()
    assert ev(before) > 0
    assert ev(at_origin) == 0
    assert ev(after) == 0


def test_lookbacks_nest():
    """A one-day count can never exceed a thirty-day count in the same cell."""
    o = np.datetime64("2020-06-01")
    times = np.array([o - np.timedelta64(d, "D") for d in (1, 5, 20)])
    s = sample_at(times, np.array([9, 9, 9]), np.full(3, 4.0), o)
    counts = [s[i, 1, 1] for i in range(len(COUNT_LOOKBACKS))]
    assert counts == sorted(counts)


def test_nothing_is_placed_outside_the_support():
    disc = Region.from_flags(radius=(41.0, 29.0, 50.0))
    spec = build_grid(disc, 16)
    o = np.datetime64("2020-06-01")
    s = build_sample(spec, np.array([o - np.timedelta64(1, "D")]),
                     np.array([0]), np.array([1e6]),
                     np.array([], dtype="datetime64[ns]"), np.array([]), o)
    assert np.all(s[:, ~spec.support] == 0)


def test_a_region_with_no_mainshock_gets_the_clipped_quiet_channel():
    o = np.datetime64("2020-06-01")
    s = sample_at(np.array([o - np.timedelta64(1, "D")]), np.array([9]),
                  np.array([4.0]), o)
    quiet = s[channel_names().index("days_since_mainshock")]
    assert quiet[SPEC.support][0] == pytest.approx(np.log1p(MAX_QUIET_DAYS))


def test_standardiser_is_per_channel_not_per_cell():
    rng = np.random.default_rng(0)
    samples = [rng.random((N_CHANNELS, 8, 8)).astype(np.float32) for _ in range(20)]
    mu, sd = fit_standardiser(samples)
    assert mu.shape == (N_CHANNELS, 1, 1) and sd.shape == (N_CHANNELS, 1, 1)
    out = standardise(samples[0], (mu, sd))
    assert out.shape == samples[0].shape
