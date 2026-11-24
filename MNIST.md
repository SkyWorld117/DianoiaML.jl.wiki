Install [MLDatasets](https://juliaml.github.io/MLDatasets.jl/stable/) in the
active Julia environment with `import Pkg; Pkg.add("MLDatasets")`.

```julia
using DianoiaML
using MLDatasets: MNIST

dataset = MNIST(:train)
inputs = reshape(dataset.features, 28, 28, 1, :)
targets = oneHot(dataset.targets, 10, Dict(digit => digit + 1 for digit in 0:9))

function mnist_model(; residual=false)
    model = Sequential()
    add_layer!(model, Conv2D; input_shape=(28, 28, 1), filter=32,
               kernel_size=(3, 3), activation_function=ReLU)
    add_layer!(model, MaxPooling2D; pool_size=(2, 2))
    add_layer!(model, Conv2D; filter=64, kernel_size=(3, 3), activation_function=ReLU)
    add_layer!(model, MaxPooling2D; pool_size=(2, 2))
    add_layer!(model, Flatten)
    add_layer!(model, Dense; layer_size=128, activation_function=ReLU)
    if residual
        branch = ResNet()
        add_layer!(branch, Dense; input_shape=(128,), layer_size=64, activation_function=ReLU)
        add_layer!(branch, Dense; layer_size=128, activation_function=None)
        add_layer!(model, Residual(branch))
    end
    add_layer!(model, Dense; layer_size=10, activation_function=Softmax)
    return model
end

model = mnist_model()
Adam.fit(; model, input_data=inputs, output_data=targets,
         loss_function=Categorical_Cross_Entropy_Loss, monitor=Classification,
         epochs=1, batch=128)
```

Call `mnist_model(; residual=true)` for the residual variant.
