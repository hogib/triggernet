# Model

`src/triggernet/model.py`. 21,345 parameters.

## A correction, not a map

```
logits   = log(long_term_map) + f(inputs)
forecast = softmax(logits over the support)
```

The long-term map is worth +0.48 nats per earthquake over uniform. A network
asked to output a map from scratch would spend its capacity rediscovering that
before it could add anything. Predicting the deviation instead means the model
only has to learn the triggering kernel — the part that is actually unknown.

Two consequences make this trainable on a catalogue of this size.

**It starts at the baseline exactly.** The final 1×1 convolution is initialised
to zero, so `f ≡ 0` and the untrained model reproduces smoothed seismicity to
floating-point precision. Every reported gain is a measured departure from a
strong forecast, not from noise.

**It cannot collapse to nothing useful.** A degenerate constant output means
`f = 0`, which is the baseline rather than chance.

## Architecture

```
[Conv2d(3×3) → GroupNorm → GELU → Dropout2d] × depth
Conv2d(1×1) → per-cell log-intensity correction
```

**Fully convolutional**, with no dense layer anywhere. The model trains pooled
across regions and must apply the same kernel to crust it has never seen; a
dense layer would tie parameters to absolute grid position and destroy that. It
also means the model runs unchanged at any grid size.

**GroupNorm** rather than BatchNorm: event counts per window vary by orders of
magnitude, so batch statistics are unstable.

**Small on purpose.** Pooled across regions this is ~10⁴ training events, not
10⁶.

## Loss

The negative log-likelihood of the observed events under the forecast:

```
L = -Σ log p(cell of each event)
```

This is exactly the evaluation metric, so nothing is lost translating between
what is optimised and what is reported.

One implementation detail matters. Event cells are padded to a fixed width per
batch, and padding indexes cell 0 — which may lie outside the support and
therefore carry `-inf`. Masking by multiplication gives `-inf × 0 = NaN`, so the
mask must *exclude* those entries rather than scale them. `test_padded_events_do_not_poison_the_loss` pins it.
