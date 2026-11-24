A `Graph` wires inputs and `Node(layer, parents...)` calls in topological
order. Parent indices refer to inputs first and then to earlier nodes. Nodes
with multiple parents receive a tuple. Use `outputs=(...)` to select several
outputs and `Select` to extract a tensor from a tuple.

```julia
using DianoiaML

projection = Dense(input_shape=(2, 1), layer_size=2, activation_function=None)
model = Graph(((2, 1), (2, 1)), Node(projection, 1),
              Node(share_parameters(projection), 2), Node(Add((2, 1)), 3, 4))
state = TrainingState(model, Optimizer(:Adam))
inputs = rand(Float32, 2, 3, 4)
fit!(state, [((inputs, inputs), zero(inputs))]; loss_function=Mean_Squared_Error)
```

`share_parameters` works with Dense and convolution layers. The invocations
share weights but keep distinct forward buffers. Rebuild the training state
when changing the topology or replacing parameter arrays.

## Custom layers

Implement `initialize!`, `activate!`, `backward!`, and
`supports_backward(::YourLayer) = true`. Return one input cotangent per input
and use `nothing` for masks. Trainable layers expose a named tuple from
`parameter_gradients(layer)` with pairs of parameter arrays and fixed gradient
buffers. Write parameter gradients as means over the examples in the batch.
Use `persistent_buffers(layer)` for other arrays that belong in checkpoints.
