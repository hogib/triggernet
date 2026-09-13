"""What the network sees at one forecast origin.

Not a runnable script -- imported only.

A sample is a stack of maps over the region's grid, all built from events
strictly before the origin.

**Multiple timescales, because triggering has one.** Aftershock rates decay as a
power law, so the informative lookback is not a single number: the last day
carries the sharpest spatial signal about an ongoing sequence, the last year
carries the background rate, and the levels between carry the decay. Handing the
network the same map at several lookbacks lets it learn how quickly recent
activity should stop mattering, rather than being told.

**Counts and energy, because magnitude sets the triggering strength.** A cell
that produced one M5 and a cell that produced thirty M3s have the same count and
very different futures.

**Regime as broadcast planes.** Time since the last mainshock and its magnitude
are scalars, not maps, so they enter as constant planes. The network can then
modulate its spatial response by them -- which is exactly the continuous version
of the switch in `baselines.RegimeSwitchedBlend`.

Every channel is log1p'd and standardised by statistics computed on the training
split alone.
"""
import numpy as np

from triggernet.grid import GridSpec, count_map

# Lookbacks in days for the count channels. The last entry is the whole past.
COUNT_LOOKBACKS = (1.0, 7.0, 30.0, 365.0, None)
# Lookbacks for the energy channels. Fewer: energy is dominated by the largest
# recent event, so the long windows add little the count channels do not carry.
ENERGY_LOOKBACKS = (7.0, 90.0)
# Days since the last mainshock is clipped here before the log, so a region with
# no mainshock in living memory does not produce an unbounded channel.
MAX_QUIET_DAYS = 1000.0


def channel_names():
    """Names of the input channels, in the order the model reads them.

    Returns:
        Tuple of channel names.
    """
    counts = tuple(f"count_{'all' if d is None else f'{d:g}d'}"
                   for d in COUNT_LOOKBACKS)
    energy = tuple(f"energy_{d:g}d" for d in ENERGY_LOOKBACKS)
    return counts + energy + ("days_since_mainshock", "mainshock_magnitude")


N_CHANNELS = len(channel_names())


def _window(times, origin, days):
    """Boolean mask of events in a trailing window before an origin.

    Args:
        times: Sorted event times.
        origin: Forecast origin as datetime64.
        days: Lookback in days, or None for everything before the origin.

    Returns:
        Boolean mask over `times`.
    """
    past = times < origin
    if days is None:
        return past
    return past & (times >= origin - np.timedelta64(int(round(days * 24)), "h"))


def build_sample(spec: GridSpec, times, cells, energies, mainshock_times,
                 mainshock_mags, origin) -> np.ndarray:
    """The input stack for one (region, origin) pair.

    Args:
        spec: The region's grid.
        times: Sorted event times in the region.
        cells: Flat cell index of each event, same order.
        energies: `10 ** (1.5 * magnitude)` per event, same order.
        mainshock_times: Sorted times of the region's mainshocks.
        mainshock_mags: Magnitudes of those mainshocks, same order.
        origin: Forecast origin as datetime64.

    Returns:
        float32 array of shape (N_CHANNELS, size, size). Every channel is
        built from events strictly before `origin`.
    """
    size = spec.size
    planes = []
    for days in COUNT_LOOKBACKS:
        sel = _window(times, origin, days)
        planes.append(np.log1p(count_map(cells[sel], size)))
    for days in ENERGY_LOOKBACKS:
        sel = _window(times, origin, days)
        m = np.zeros(size * size, dtype=np.float64)
        if sel.any():
            m = np.bincount(cells[sel], weights=energies[sel],
                            minlength=size * size)
        planes.append(np.log1p(m.reshape(size, size)))

    prior = mainshock_times < origin
    if prior.any():
        last = mainshock_times[prior][-1]
        quiet = float((origin - last) / np.timedelta64(1, "D"))
        mag = float(mainshock_mags[prior][-1])
    else:
        quiet, mag = MAX_QUIET_DAYS, 0.0
    planes.append(np.full((size, size), np.log1p(min(quiet, MAX_QUIET_DAYS))))
    planes.append(np.full((size, size), mag))

    stack = np.stack(planes, axis=0).astype(np.float32)
    # Nothing outside the support can be observed, so nothing there should
    # influence the convolution.
    return stack * spec.support.astype(np.float32)


def fit_standardiser(samples):
    """Per-channel mean and standard deviation over the training samples.

    Statistics are per channel, pooled over space: per-cell statistics would
    standardise away which part of a region is busy, which is the signal the
    maps exist to carry.

    Args:
        samples: Iterable of `build_sample` outputs.

    Returns:
        Tuple of (mu, sd), each shape (N_CHANNELS, 1, 1).
    """
    stacked = np.stack(list(samples), axis=0)
    mu = stacked.mean(axis=(0, 2, 3), keepdims=True)[0]
    sd = stacked.std(axis=(0, 2, 3), keepdims=True)[0] + 1e-6
    return mu.astype(np.float32), sd.astype(np.float32)


def standardise(sample, stats):
    """Applies a `fit_standardiser` result.

    Args:
        sample: A `build_sample` output.
        stats: The (mu, sd) pair from the training split.

    Returns:
        The standardised sample, same shape.
    """
    mu, sd = stats
    return (sample - mu) / sd
