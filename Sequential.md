Use `Sequential(layers...)` with configured layers, or build a stack with
`add_layer!`. The first layer needs `input_shape`. Later layers can infer their
shape when built through the stack.

```julia
using DianoiaML

model = Sequential()
add_layer!(model, Dense; input_shape=(4,), layer_size=8, activation_function=ReLU)
add_layer!(model, Dense; layer_size=2, activation_function=Softmax)

inputs = rand(Float32, 4, 3)
initialize!(model, size(inputs, 2))
predictions = activate!(model, inputs)
```

Nest configured Sequential or [ResNet](https://github.com/SkyWorld117/DianoiaML.jl/wiki/ResNet) blocks as layers. Create
a fresh instance at each position because layers store forward buffers for
backpropagation. `save_Sequential(model, path)` and `load_Sequential(path)`
store the architecture and parameters. Use [checkpoints](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Training#checkpoints)
for training state or graph models.
