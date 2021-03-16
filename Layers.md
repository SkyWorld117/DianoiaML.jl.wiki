### Functionality
Layers are the main components of the network `Sequential` and they are all mutable constructors. Up to now, the framework supports `Conv2D`, `MaxPooling2D` and `Dense`. 

### Conv2D
`Conv2D` is a layer that executes 2-dimensional convolution with biases. 
```julia
Conv2D(;input_filter::Int64, filter::Int64, input_size::Int64, input2D_size::Tuple{Int64, Int64}, padding::Int64=0, kernel_size::Tuple{Int64, Int64}, step_x::Int64=1, step_y::Int64=1, activation_function::Module, randomization::Bool=true)
```
`input_filter`: the number of dimensions from input data

`filter`: the number of dimensions for output data

`input_size`: the total number of inputs for a single data (`size(input_data, 1)`), can be given with `def`, `Gdef` or `Ddef`, unless it is the first layer in the network

`input2D_size`: the shape of input data, a tuple of two integers and the batch size should not be given

`padding`: the number of outer rings for padding

`kernel_size`: the shape of kernel, a tuple of two integers, default `true`

`step_x`: the moving step size in horizontal direction, default `1`

`step_y`: the moving step size in vertical direction, default `1`

`activation_function`: a chosen activation function

`randomization`: generate the filters with Glorot Uniform or set as zeros

### MaxPooling2D
`MaxPooling2D` is a layer that executes 2-dimensional maxpooling on the input data. 
```julia
MaxPooling2D(;input_filter::Int64, input_size::Int64, input2D_size::Tuple{Int64, Int64}, kernel_size::Tuple{Int64, Int64}, step_x::Int64=kernel_size[2], step_y::Int64=kernel_size[1], activation_function::Module)
```
`input_filter`: the number of dimensions from input data

`input_size`: the total number of inputs for a single data (`size(input_data, 1)`), can be given with `def`, `Gdef` or `Ddef`, unless it is the first layer in the network

`input2D_size`: the shape of input data, a tuple of two integers and the batch size should not be given

`kernel_size`: the shape of kernel, a tuple of two integers, default `true`

`step_x`: the moving step size in horizontal direction, default `kernel_size[2]`

`step_y`: the moving step size in vertical direction, default `kernel_size[1]`

`activation_function`: a chosen activation function

### Dense
`Dense`, also known as the full-connected layer. 
```julia
Dense(;input_size::Int64, layer_size::Int64, activation_function::Module, randomization::Bool=true)
```
`input_size`: the total number of inputs for a single data (`size(input_data, 1)`), can be given with `def`, `Gdef` or `Ddef`, unless it is the first layer in the network

`layer_size`: the total number of neurons in the layer

`activation_function`: a chosen activation function

`randomization`: generate the filters with Glorot Uniform or set as zeros

### UpSampling2D
`UpSampling2D` can make the output size of a picture larger and it uses the "nearest" method. 
```julia
UpSampling2D(;input_filter::Int64, input_size::Int64, input2D_size::Tuple{Int64, Int64}, size::Tuple{Int64, Int64}, activation_function::Module)
```
`input_filter`: the number of dimensions from input data

`input_size`: the total number of inputs for a single data (`size(input_data, 1)`), can be given with `def`, `Gdef` or `Ddef`, unless it is the first layer in the network

`input2D_size`: the shape of input data, a tuple of two integers and the batch size should not be given

`size`: the expected size of each element in the input, a tuple of two integers