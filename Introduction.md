### Foreword
YisyAIFramework.jl is an AI Framework which helps us to create a artificial neural network in a few rows of code just like Keras. Since I am new to machine learning and Julia, this is actually a project that helps me understand the structure of other AI Frameworks like TensorFlow or Keras, and I cannot even guarantee correct mathmatical formulars or syntax, so any trouble-shootings or advice are appreciated.

### Installation and environment settings
The package is now registered in [General](https://github.com/JuliaRegistries/General). To install the package, simply type the following code in either REPL or a `.jl` file then execute it: 
```julia
using Pkg
Pkg.add("YisyAIFramework")
```
You can also press `]` in REPL to activate `Pkg` directly and install the package with the following command:
```julia
add "YisyAIFramework"
```

This package is dependent on [HDF5.jl](https://github.com/JuliaIO/HDF5.jl) and [LoopVectorization.jl](https://github.com/chriselrod/LoopVectorization.jl), please make sure that these two packages are installed properly. 

The framework uses `Float32` to handle data in order to avoid consuming too much RAM. Up to now, Julia still has an issue with its RAM management on Windows and that may make the framework slightly slower. For a better performence, you may consider to use macOS, Linux or [WSL](https://docs.microsoft.com/en-us/windows/wsl/install-win10) instead. 

Since the multithreading of `BLAS` performs not well, it is **strongly recommended** to set it as a single thread before training for a better performence. 
```julia
using LinearAlgebra
BLAS.set_num_threads(1)
``` 

However, it is still recommended to execute the whole program with multithreading via `julia -t` with the number of all your CPU threads. 

### Example
The code below shows bascially how everything works like. 
```julia
using MLDatasets, LinearAlgebra, YisyAIFramework
BLAS.set_num_threads(1)

train_x, train_y = MNIST.traindata()
dict = Dict{Int64, Int64}(1=>1, 2=>2, 3=>3, 4=>4, 5=>5, 6=>6, 7=>7, 8=>8, 9=>9, 0=>10)

model = Sequential()

model.add_layer(model, Conv2D(input_filter=1, filter=16, input_size=784, input2D_size=(28,28), kernel_size=(3,3), activation_function=ReLU))
model.add_layer(model, Conv2D(input_filter=16, filter=32, input_size=def, input2D_size=(26,26), kernel_size=(3,3), activation_function=ReLU))
model.add_layer(model, MaxPooling2D(input_filter=32, input_size=def, input2D_size=(24,24), kernel_size=(2,2), activation_function=None))
model.add_layer(model, Dense(input_size=def, layer_size=128, activation_function=ReLU))
model.add_layer(model, Dense(input_size=def, layer_size=10, activation_function=Softmax_CEL))

Minibatch_GD.fit(sequential=model, input_data=flatten(train_x, 3), output_data=One_Hot(train_y, 10, dict), loss_function=Cross_Entropy_Loss, monitor=Classification, epochs=50, batch=128)
```