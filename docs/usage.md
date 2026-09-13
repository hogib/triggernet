# Usage

```
uv sync
uv run triggernet train --help
```

## Training

```
uv run triggernet train \
  --catalog-path ../cnn_earthquake/catalogs/catalog_current.csv
```

Reports the baselines and the model on the temporal test split, with a
per-region breakdown.

## Testing transfer to unseen crust

```
uv run triggernet train \
  --catalog-path <catalogue> \
  --hold-out-regions 37,27 39,42
```

Adds two further splits: the held-out regions over all years, and over held-out
years only. Any training region within 400 km of a held-out one is dropped.

## Flags worth knowing

| flag | default | effect |
|---|---|---|
| `--train-until` / `--val-until` | 2019-01-01 / 2022-01-01 | the temporal split |
| `--hold-out-regions` | none | regions withheld entirely |
| `--lats` / `--lons` / `--radius-km` | 3×6 grid, 150 km | the candidate regions |
| `--forward-days` | 7 | window each forecast covers |
| `--sigma` | 2.0 | smoothing width of the long-term map |
| `--width` / `--depth` | 32 / 3 | model capacity |
| `--seeds` | 42,43,44 | one model each, reported separately |

`--alpha`, `--mainshock-mag` and `--mainshock-days` configure the baseline.
Changing them changes what the model is compared against; report them with any
result.

## Reading the output

```
regime blend vs long-term   IG/event +0.270     <- the bar
triggernet vs long-term     IG/event +0.870     <- the model
model beats the blend in 17/17 regions
```

The per-region line is the one to trust. A pooled gain can be a single
aftershock sequence; a gain in most regions is a kernel.
