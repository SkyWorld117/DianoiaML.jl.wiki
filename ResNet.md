`ResNet` builds a stack with the same layer builder as
[Sequential](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Sequential). Wrap a shape-preserving stack in
`Residual(branch)` to add its output to its input.

```julia
using DianoiaML

branch = ResNet()
add_layer!(branch, Dense; input_shape=(4,), layer_size=8, activation_function=ReLU)
add_layer!(branch, Dense; layer_size=4, activation_function=None)
model = Sequential(Residual(branch))
```

A residual branch may also be a Sequential stack. Build a fresh branch for
each residual block. The [MNIST example](https://github.com/SkyWorld117/DianoiaML.jl/wiki/MNIST) includes a residual variant.
