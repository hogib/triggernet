# triggernet documentation

| page | what it covers |
|---|---|
| [results.md](results.md) | measured skill against the baselines |
| [model.md](model.md) | the residual formulation and why it is trainable here |
| [data.md](data.md) | inputs, pooling across regions, and the splits |
| [usage.md](usage.md) | the CLI and its flags |

## Orientation

A forecast is a probability map over a grid: where the next week's earthquakes
will fall. The model does not produce that map. It produces a **correction** to
smoothed past seismicity, which is already worth +0.48 nats per earthquake over
a uniform map.

The loss is the evaluation metric — the negative log-likelihood of the events
that occurred — so a training curve and a result are the same quantity.

The bar is the regime-switched blend measured in
[`ratemap`](../../ratemap): blend recent activity into the long-term map after a
mainshock, otherwise don't.
