# Data

`src/triggernet/features.py`, `dataset.py`.

## A sample

One (region, origin) pair: a stack of maps built from events strictly before the
origin, the long-term map at that origin, and the cells of the events that fell
in the following week.

## Channels

| channel | why |
|---|---|
| `count_1d`, `count_7d`, `count_30d`, `count_365d`, `count_all` | triggering decays as a power law, so the informative lookback is not one number. The last day carries the sharpest signal about an ongoing sequence, the last year the background rate, and the levels between carry the decay. |
| `energy_7d`, `energy_90d` | magnitude sets triggering strength. One M5 and thirty M3s have the same count and very different futures. |
| `days_since_mainshock`, `mainshock_magnitude` | broadcast as constant planes, letting the network modulate its spatial response by regime — the continuous version of the baseline's binary switch. |

All log1p'd, standardised per channel on training statistics, and zeroed
outside the support.

## Pooling across regions

A single 150 km disc yields ~10³ events over eighteen years. That sample size is
what defeated earlier attempts in this family of projects. Eighteen regions
yield ~10⁴, and a fully convolutional model applies one kernel to all of them.

This is the only reason a learned model is worth attempting here.

## Splits

**Temporal** — origins before 2019 train, 2019–2022 validate, 2022–2025 test.
Asks whether a kernel learned from the past forecasts the future.

**Regional** — whole regions withheld, with every training region within 400 km
of one dropped so no aftershock sequence spans the split. Asks whether the
kernel is a property of seismicity or of the crust it was fitted to.

**Strict** — held-out regions restricted to held-out years. Both at once.

## Windows with no events are dropped

A forecast of *where* events will fall has nothing to be scored on when none
occur, and including empty windows would weight the loss by how quiet a period
was rather than how well it was placed. Applied identically to the model and
the baselines, so the comparison is over the same rows.

The consequence is worth stating: this forecasts where, conditional on
something happening. It does not forecast whether.
