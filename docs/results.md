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
triggernet vs long-term     1578 windows   9874 events   +0.870   95% CI [+0.486, +1.284]
```

Beats the blend in **17 of 17 regions**, so the gain is not one aftershock
sequence:

| region | events | model | blend |
|---|---|---|---|
| 37.0, 27.0 | 1058 | +2.225 | +1.406 |
| 37.0, 30.0 | 201 | +0.474 | −0.028 |
| 37.0, 33.0 | 37 | +0.452 | +0.059 |
| 37.0, 36.0 | 2626 | +0.351 | +0.061 |
| 37.0, 39.0 | 844 | +0.775 | +0.079 |
| 37.0, 42.0 | 51 | +0.013 | −0.014 |
| 39.0, 27.0 | 805 | +1.941 | +0.536 |
| 39.0, 30.0 | 142 | +1.522 | +0.063 |
| 39.0, 33.0 | 42 | +0.425 | +0.082 |
| 39.0, 36.0 | 1605 | +0.648 | +0.103 |
| 39.0, 39.0 | 1623 | +0.788 | +0.179 |
| 39.0, 42.0 | 259 | +0.439 | +0.076 |
| 41.0, 27.0 | 162 | +0.497 | +0.065 |
| 41.0, 30.0 | 174 | +0.872 | +0.096 |
| 41.0, 33.0 | 69 | +0.472 | +0.029 |
| 41.0, 36.0 | 93 | +0.411 | +0.009 |
| 41.0, 42.0 | 83 | +0.165 | +0.082 |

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

## Limits

**Two held-out regions.** The regional claim rests on 2 regions and, in the
strictest split, 273 windows. Consistent across seeds and both regions, but
the intervals are wide.

**Regions overlap at the default spacing**, so pooled intervals on the
temporal split are optimistic. Per-region sign counts are the robust figure.

**Windows with no events are dropped.** The forecast answers *where*, given
that something occurs. It says nothing about whether a week is busy or quiet.

**One catalogue, one magnitude threshold, one forecast horizon.**
