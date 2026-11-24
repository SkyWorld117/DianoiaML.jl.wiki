The [repository quick start](https://github.com/SkyWorld117/DianoiaML.jl#quick-start) trains a one-layer model.
See [Sequential](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Sequential) for adding layers and [MNIST](https://github.com/SkyWorld117/DianoiaML.jl/wiki/MNIST)
for a complete convolutional classifier.

Put the examples on the last axis of each tensor. Dense layers project the
first axis, images use `width × height × channels × examples`, and sequence
models use `features × tokens × examples`. Layer `input_shape` describes one
example. When adding a layer to a stack, supply that shape for the first layer.
Later layers can infer it from the preceding output.

Use [TrainingState](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Training) to train from batches or run inference with
`forward!(state, inputs; training=false)`. Inference disables dropout.
