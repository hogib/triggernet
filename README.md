# triggernet

A learned spatiotemporal triggering kernel: a convolutional **correction** to
smoothed seismicity, trained pooled across regions and scored by information
gain per earthquake.

## The result

Turkish catalogue, 2007–2025, M≥3.0, 7-day forecasts. The bar is the
regime-switched blend from [`ratemap`](../ratemap) — blend recent activity into
the long-term map after a mainshock, otherwise don't.

| split | model | baseline | regions |
|---|---|---|---|
| unseen years, seen regions | **+0.870** | +0.270 | 17 / 17 |
| unseen crust | **+0.710** | +0.327 | 2 / 2 |
| unseen crust **and** unseen years | **+1.527** | +1.144 | 2 / 2 |

Nats per earthquake over the long-term map. Three seeds, consistent on all
three splits. Full numbers in [docs/results.md](docs/results.md).

The kernel transfers to crust the model never trained on, which is the claim
that matters: it has learned how seismicity triggers, not where the faults are.
The long-term map already supplies fault geometry for free.

## Why it works when a CNN on the same catalogue did not

**It predicts a correction, not a map.** `logits = log(long_term_map) + f(x)`,
with the final layer zero-initialised. An untrained network reproduces smoothed
seismicity exactly, so training departs from a forecast already worth +0.48 nats
over uniform rather than from noise.

**It is pooled across regions.** One 150 km disc gives ~10³ events. Eighteen
give ~10⁴, and a fully convolutional model applies one kernel to all of them.

**The loss is the metric.** Both are the negative log-likelihood of the events
that occurred, so there is no gap between what is optimised and what is
reported.

21,345 parameters.

## Running

```
uv sync
uv run triggernet train --catalog-path <catalogue> --hold-out-regions 37,27 39,42
```

See [docs/usage.md](docs/usage.md).
