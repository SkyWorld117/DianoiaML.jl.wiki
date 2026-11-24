`Dense(; input_shape, layer_size, activation_function, randomization=true, precision=Float32)`
projects the first axis to `layer_size` and preserves the following axes.
It accepts variable token lengths. Weights use Glorot initialization by
default. Set `randomization=false` for zero weights. Biases start at zero.
