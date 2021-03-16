`Conv2D` is a layer that executes 2-dimensional convolution with biases. 
```julia
Conv2D(;input_filter::Int64, filter::Int64, input_size::Int64, input2D_size::Tuple{Int64, Int64}, padding::Int64=0, kernel_size::Tuple{Int64, Int64}, step_x::Int64=1, step_y::Int64=1, activation_function::Module, randomization::Bool=true)
```
`input_filter`: the number of dimensions from input data

`filter`: the number of dimensions for output data

`input_size`: the total number of inputs for a single data (`size(input_data, 1)`), can be set automatically, unless it is the first layer in the network

`input2D_size`: the shape of input data, a tuple of two integers and the batch size should not be given

`padding`: the number of outer rings for padding

`kernel_size`: the shape of kernel, a tuple of two integers, default `true`

`step_x`: the moving step size in horizontal direction, default `1`

`step_y`: the moving step size in vertical direction, default `1`

`activation_function`: a chosen activation function

`randomization`: generate the filters with Glorot Uniform or set as zeros