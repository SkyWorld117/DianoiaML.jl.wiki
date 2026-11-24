A `Graph` connects named inputs and nodes. List nodes in dependency order.
Pass inputs as a named tuple or a tuple in the graph's declared order.
Use `outputs=(:name, ...)` to return several values and `Select` to pick a
component of a nested output.

```julia
using DianoiaML

projection = Dense(2, 2)
model = Graph(; inputs=(:a, :b),
              nodes=(left=Node(projection, :a), right=Node(projection, :b),
                     combined=Node(Add(), :left, :right)))
state = TrainingState(model, Adam())
inputs = rand(Float32, 2, 3, 4)
fit!(state, [((a=inputs, b=inputs), zero(inputs))]; loss=MeanSquaredError())
```

Reusing the projection shares its parameters while each node owns separate
buffers. Parameter names include the graph node names. Supply `input_shapes`
as a named tuple to check known dimensions during construction.

## Custom layers

Subtype `AbstractLayer` and implement `forward!(layer, cache, input, mode)`
and `backward!(layer, cache, input, upstream; compute_parameters)`. Return
the input cotangent or a tuple of cotangents. Use `nothing` for masks.
`mode` is `false` during inference and supplies `mode.rng` during training.
`layer_cache(layer)` creates one invocation's buffers. Expose named parameter
arrays with `layer_parameters(layer)` and corresponding gradient buffers with
`layer_gradients(layer, cache)`. Write each gradient as a mean over examples.
Implement `output_shape(layer, input_shape)` for construction-time shape
checks and `persistent_buffers(layer)` for non-parameter checkpoint arrays.
