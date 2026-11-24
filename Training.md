## Array-based training

`SGD.fit`, `Adam.fit`, and `AdaBelief.fit` accept `model`, `input_data`,
`output_data`, `loss_function`, and `monitor`. Supply floating-point arrays with
examples on the last axis. `batch` is the number of examples per update and each
epoch includes the final partial batch. For SGD, use `batch=1` for stochastic
updates or `batch=size(input_data, ndims(input_data))` for full-batch updates.
Use `shuffle=false` for ordered batches or pass an `rng` for repeatable shuffling.

Adam and AdaBelief start fresh optimizer moments on each call. See the
[API reference](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Reference) for optimizer defaults.

## Training state

Use `fit!(state, batches; loss_function, epochs=1, accumulate=1)` with an
iterable of `(inputs, targets)` or a zero-argument factory that creates one.
Use `forward!`, `backward!`, and `step!` to control the same loop manually.

```julia
using DianoiaML

model = Sequential(Dense(input_shape=(2,), layer_size=1, activation_function=None))
state = TrainingState(model, Optimizer(:Adam; α=0.001); seed=42)
inputs = Float32[1 2; 2 4]
targets = Float32[1 2]

forward!(state, inputs)
backward!(state, targets; loss_function=Mean_Squared_Error)
step!(state; clip_norm=1.0)

mktempdir() do directory
    path = save_checkpoint(joinpath(directory, "training.h5"), state)
    load_checkpoint!(state, path)
end
```

Repeated backward calls accumulate a mean weighted by the number of examples.
`set_group!(state, layer; α=0.001, trainable=false)` changes group settings.
Use floating-point CPU arrays or views for data, and tuples for multiple inputs.
Integer and Boolean tensors can carry indices or masks. A callable loss may
return output cotangents directly.

## Checkpoints

`state_dict(model)` snapshots named parameters and persistent buffers.
`save_checkpoint` also stores optimizer groups and moments, pending gradients,
epoch progress, and the built-in dropout stream. Rebuild the same model and
parameter ties before calling `load_checkpoint!`. The batch iterator owns its
position and random state. For architecture files, see
[Sequential](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Sequential) and [GAN](https://github.com/SkyWorld117/DianoiaML.jl/wiki/GAN).
