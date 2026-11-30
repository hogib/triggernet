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

## Reproducing the results

Two runs produce every number in [results.md](results.md). Both take roughly
five to fifteen minutes on a single GPU.

**Run 1 — the temporal split, all regions.** Produces the `+0.871` figure and
the 17/17 per-region table.

```
uv run triggernet train \
  --catalog-path ../cnn_earthquake/catalogs/catalog_current.csv \
  --epochs 30 --seeds 42,43,44
```

**Run 2 — the regional and strict splits.** Produces `+0.710` and `+1.527`.

```
uv run triggernet train \
  --catalog-path ../cnn_earthquake/catalogs/catalog_current.csv \
  --hold-out-regions 37,27 39,42 \
  --epochs 30 --seeds 42,43,44
```

Every other setting is a default, so the commands above are the full
specification. Run 2 trains on only 8 regions and 1,826 samples, because
holding out two regions drops every training region within 400 km of them.

### The catalogue

```
catalog_current.csv -> catalog_afad_full_2026-08-30.csv
576,830 rows    md5 da6566bda93db907a130dd195a20e088
```

Any CSV with `Date`, `Latitude`, `Longitude`, `Magnitude` columns works; `Date`
is parsed as `%d/%m/%Y %H:%M:%S`.

### Environment

```
Python 3.12.13   torch 2.14.0+cu130   numpy 2.5.3   pandas 3.0.5   scipy 1.18.1
NVIDIA RTX 3060 Ti, CUDA 13.0
```

`uv sync` pins these from `uv.lock`. The run works on CPU, more slowly.

### On exact reproducibility

`seed_everything` fixes Python, NumPy and torch RNGs, so data order and weight
initialisation are deterministic. cuDNN convolution kernels are not, so the
third decimal moves between runs on the same seed — the temporal split gave
`+0.870` on one run of seed 42 and `+0.871` as a three-seed mean on the next.

What is stable across reruns is what the claims rest on: the per-region sign
counts, the ordering against the baseline, and the seed-to-seed spread. Treat
any single third decimal as noise. For bit-identical runs set
`torch.use_deterministic_algorithms(True)` and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, at some cost in speed.

## Keeping a run

```
uv run triggernet train --catalog-path <catalogue> --save-dir runs/temporal
```

`--save-dir` keeps each seed's best-epoch weights with the training
standardiser (`seed<N>.pt`), the printed scores (`results.json`), one row per
scored window (`windows.csv`) and a provenance record (`provenance.json`: argv,
arguments, commit, versions, catalogue hash), written last so its presence
marks a finished run. Each epoch logs the losses, learning rate, seconds per
epoch and an upper bound on the time left.

## Exporting forecast maps

```
uv run triggernet export --run-dir runs/temporal \
    --start 2022-01-01 --end 2025-09-18 --step-days 1 \
    --out runs/temporal/maps_2022_2025.npz
```

Writes the long-term, blend and model maps of every region at every origin
(daily here, though scoring origins are weekly; every input is built from
events before the origin), the region geometry and the catalogue's events, for
figures and animations. The maps say where events will fall if any do, not
whether any will.

## Seeing what the model does

```
uv run triggernet demo --catalog-path <catalogue>
```

Trains one seed, then renders four maps side by side for a chosen window: the
historical map, the baseline's, the model's, and where the earthquakes actually
landed. Each is scaled to its own maximum, so the shading shows *where* a
forecast puts probability; the information gains printed below are the
comparison.

By default it shows the median window and the **worst** window. That is
deliberate — the model sharpens its forecast, which pays roughly threefold when
the concentration is right and costs more than a vague forecast when it is
wrong. A demo of only the wins misrepresents the method.

```
--show typical best worst largest    which windows to render
--date 2023-02-06                    also render the window nearest a date
```

`--date` picks the busiest region among those sharing that origin.
