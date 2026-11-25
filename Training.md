## Fit a model

Pair a model with `SGD()`, `Adam()`, `AdamW()`, `RMSProp()`, or `AdaBelief()`
in a `TrainingState`. Each optimizer accepts `lr`. Reuse the state across fits
to keep optimizer moments. See the [optimizer reference](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Reference).

```julia
using DianoiaML

model = Sequential(Dense(2, 1))
state = TrainingState(model, Adam(; lr=0.001); seed=42)
inputs = Float32[1 2; 2 4]
targets = Float32[1 2]
fit!(state, batches(inputs, targets; batch_size=2); loss=MeanSquaredError())
```

`batches` takes views along the last axis and includes the final partial batch.
Use `batch_size=1` for stochastic updates or the full example count for a
full-batch update. Set `shuffle=false` for ordered batches or provide an `rng`.
The trainer also accepts iterables of `(inputs, targets)` or factories that
produce them. Tuples and named tuples can carry inputs such as Boolean masks.

## Manual training

```julia
forward!(state, inputs)
backward!(state, targets; loss=MeanSquaredError())
step!(state; clip_norm=1.0)
predictions = predict(model, inputs)
```

Call `backward!(state, upstream)` to supply an output cotangent directly.
Repeated backward passes accumulate gradients weighted by example count.
Use `accumulate` in `fit!` to set the number of batches per update.
`set_group!(state, layer; lr=0.001, trainable=false)` changes group settings.

## Repeated batches

```julia
inference = prepare(model, inputs)
predictions = predict(inference, inputs)

training = prepare(state, inputs, targets; loss=MeanSquaredError())
fit!(training, batches(inputs, targets; batch_size=2))
```

Prepared inference reuses its output buffers. Copy a prediction to retain it
across calls. Training plans reuse the state's workspace and also accept
`step!(training, inputs, targets)`. Batches with other shapes or dtypes still
work through the ordinary execution path.

## Checkpoints

`state_dict(model)` snapshots named parameters and persistent buffers.
`save_checkpoint(path, state)` also stores optimizer moments, pending
gradients, epoch count, and dropout randomness. Rebuild the same architecture
and parameter ties in Julia before using `load_checkpoint!(state, path)`.
The batch iterator owns its position and shuffle state.
The format also supports [GAN training states](https://github.com/SkyWorld117/DianoiaML.jl/wiki/GAN).
