`Dense`, also known as the full-connected layer. 
```julia
Dense(;input_size::Int64, layer_size::Int64, activation_function::Module, randomization::Bool=true)
```
`input_size`: the total number of inputs for a single data (`size(input_data, 1)`), can be set automatically, unless it is the first layer in the network

`layer_size`: the total number of neurons in the layer

`activation_function`: a chosen activation function

`randomization`: generate the weights and biases with Glorot Uniform or set as zeros