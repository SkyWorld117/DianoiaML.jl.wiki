`UpSampling2D` can make the output size of a picture larger and it uses the "nearest" method. 
```julia
UpSampling2D(;input_filter::Int64, input_size::Int64, input2D_size::Tuple{Int64, Int64}, size::Tuple{Int64, Int64}, activation_function::Module)
```
`input_filter`: the number of dimensions from input data

`input_size`: the total number of inputs for a single data (`size(input_data, 1)`), can be set automatically, unless it is the first layer in the network

`input2D_size`: the shape of input data, a tuple of two integers and the batch size should not be given

`size`: the expected size of each element in the input, a tuple of two integers