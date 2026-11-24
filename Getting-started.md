The [repository quick start](https://github.com/SkyWorld117/DianoiaML.jl#quick-start) trains a one-layer model.
See [Sequential](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Sequential) for stacking layers and [MNIST](https://github.com/SkyWorld117/DianoiaML.jl/wiki/MNIST)
for a convolutional classifier.

Put examples on the last axis. Dense projects the first axis, images use
`width × height × channels × examples`, and sequence models use
`features × tokens × examples`. Specify only the dimensions that determine a
layer's parameters, such as feature width or channel count. Token and batch
lengths come from the data.

Use [TrainingState](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Training) to train from batches and `predict(model, inputs)`
for inference. Prediction has its own buffers and disables dropout.
