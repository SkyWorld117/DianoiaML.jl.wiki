Install [MLDatasets](https://juliaml.github.io/MLDatasets.jl/stable/) in your
Julia environment with `import Pkg; Pkg.add("MLDatasets")`.

```julia
using DianoiaML
using MLDatasets: MNIST

dataset = MNIST(:train)
inputs = reshape(dataset.features, 28, 28, 1, :)
targets = oneHot(dataset.targets, 10, Dict(digit => digit + 1 for digit in 0:9))

function mnist_model(; residual=false)
    branch = residual ? (Residual(Sequential(Dense(128, 64; activation=ReLU()),
                                             Dense(64, 128))),) : ()
    return Sequential(
        Conv2D(1, 32; kernel_size=(3, 3), activation=ReLU()),
        MaxPooling2D((2, 2)),
        Conv2D(32, 64; kernel_size=(3, 3), activation=ReLU()),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(64 * 5 * 5, 128; activation=ReLU()),
        branch...,
        Dense(128, 10);
        input_shape=(28, 28, 1),
    )
end

model = mnist_model()
state = TrainingState(model, Adam())
fit!(state, batches(inputs, targets; batch_size=128);
     loss=CrossEntropyWithLogits(), monitor=Classification(), epochs=1)
```

Call `mnist_model(; residual=true)` for the residual variant. Use `Softmax()`
on predicted logits when probabilities are needed.
