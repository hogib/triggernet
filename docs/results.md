# Results

Turkish catalogue, 2007–2025, M≥3.0, 18 disc regions of 150 km radius, 7-day
forecasts on a 16×16 grid. Information gain in nats per earthquake against the
long-term map; intervals bootstrapped over windows. Three seeds.

**The learned kernel beats the regime-switched blend on every split, in every
region, for every seed.**

## Unseen years, seen regions

Trained on origins before 2019, validated to 2022, tested 2022–2025.

```
long-term vs uniform        1578 windows   9874 events   +0.505
regime blend vs long-term   1578 windows   9874 events   +0.270
triggernet vs long-term     1578 windows   9874 events   +0.871
```

Per seed: +0.870, +0.858, +0.886.

Beats the blend in **17 of 17 regions**, so the gain is not one aftershock
sequence:

| region | events | model | blend |
|---|---|---|---|
| 37.0, 27.0 | 1058 | +2.217 | +1.406 |
| 37.0, 30.0 | 201 | +0.494 | −0.028 |
| 37.0, 33.0 | 37 | +0.379 | +0.059 |
| 37.0, 36.0 | 2626 | +0.377 | +0.061 |
| 37.0, 39.0 | 844 | +0.822 | +0.079 |
| 37.0, 42.0 | 51 | +0.006 | −0.014 |
| 39.0, 27.0 | 805 | +1.938 | +0.536 |
| 39.0, 30.0 | 142 | +1.513 | +0.063 |
| 39.0, 33.0 | 42 | +0.399 | +0.082 |
| 39.0, 36.0 | 1605 | +0.615 | +0.103 |
| 39.0, 39.0 | 1623 | +0.767 | +0.179 |
| 39.0, 42.0 | 259 | +0.484 | +0.076 |
| 41.0, 27.0 | 162 | +0.469 | +0.065 |
| 41.0, 30.0 | 174 | +0.891 | +0.096 |
| 41.0, 33.0 | 69 | +0.493 | +0.029 |
| 41.0, 36.0 | 93 | +0.385 | +0.009 |
| 41.0, 42.0 | 83 | +0.127 | +0.082 |

## Unseen crust

Two regions withheld entirely, every training region within 400 km of them
dropped. The model trains on 8 regions and 1,826 samples.

```
                              model    blend
unseen crust, all years       +0.710   +0.327     2/2 regions, 3/3 seeds
unseen crust AND unseen years +1.527   +1.144     2/2 regions, 3/3 seeds
```

Per seed on unseen crust: +0.686, +0.618, +0.827.

The kernel transfers. It is a property of how seismicity triggers, not of the
particular faults it was fitted to — which matters, because the long-term map
already supplies fault geometry for free and a model that only memorised it
would gain nothing here.

In the strictest split the long-term map itself scores **−0.281**: over
2022–2025 those two regions produced events away from their historical pattern.
The blend recovers +1.144 and the model +1.527, so both are doing real work
precisely where the static map fails.

## Smaller than the baseline it beats

21,345 parameters. The correction is initialised to zero, so an untrained
network reproduces the long-term map exactly and every reported gain is a
measured departure from a strong forecast.

## The model also works where the baseline cannot

The baseline's rule declines to act in quiet windows, so it returns the
historical map unchanged and scores exactly zero there by construction. The
model has no switch and keeps adjusting:

| regime | windows | model median | baseline median | model positive |
|---|---|---|---|---|
| post-mainshock | 111 | +1.118 | +0.242 | 107/111 |
| quiet | 50 | +0.641 | +0.000 | 41/50 |

Windows with at least 8 events, temporal test split, one seed. Part of the
model's margin comes from quiet periods the rule ignores entirely.

## Where it fails

`triggernet demo --show worst` renders it. On 6 February 2023 — Kahramanmaraş,
M7.8, 905 events in the following week — the model scores **−0.792** against
the baseline's −0.102 and the historical map's zero.

The rupture tore roughly 200 km through crust with no recent activity. The
model sharpened confidently onto the existing cluster; the earthquake went
elsewhere. Sharpening is a bet, and the largest event in the catalogue is the
one it loses worst.

## Limits

**Two held-out regions.** The regional claim rests on 2 regions and, in the
strictest split, 273 windows. Consistent across seeds and both regions, but
the intervals are wide.

**Regions overlap at the default spacing**, so pooled intervals on the
temporal split are optimistic. Per-region sign counts are the robust figure.

**Windows with no events are dropped.** The forecast answers *where*, given
that something occurs. It says nothing about whether a week is busy or quiet.

**One catalogue, one magnitude threshold, one forecast horizon.**

**Exact figures are not bit-reproducible.** cuDNN convolution kernels are
non-deterministic, so a rerun moves the third decimal. The sign counts and the
seed-to-seed spread are stable; see [usage.md](usage.md#reproducing-the-results).
