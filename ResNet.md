Use `Residual(branch)` for a shape-preserving skip connection. The branch
can be a single layer, a sequential stack, or a graph with one tensor input
and output.

```julia
using DianoiaML

branch = Sequential(Dense(4, 8; activation=ReLU()), Dense(8, 4))
model = Sequential(Residual(branch))
```

The [MNIST example](https://github.com/SkyWorld117/DianoiaML.jl/wiki/MNIST) includes a residual variant.
