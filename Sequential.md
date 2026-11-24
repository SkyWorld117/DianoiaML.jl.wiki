Use `Sequential(layers...)` to compose configured layers in order.
Supply an optional `input_shape` to validate spatial or reshape dimensions
at construction. It excludes the example axis.

```julia
using DianoiaML

model = Sequential(Dense(4, 8; activation=ReLU()), Dense(8, 2), Softmax())
predictions = predict(model, rand(Float32, 4, 3))
```

Sequences, [residual branches](https://github.com/SkyWorld117/DianoiaML.jl/wiki/ResNet), and [graphs](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Graphs) can
appear as layers. Reuse a layer instance to share its weights. Each invocation
gets separate execution buffers. Use [checkpoints](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Training#checkpoints)
to store parameters and training state.
