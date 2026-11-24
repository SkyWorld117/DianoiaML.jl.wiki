`Conv2D` applies a 2D convolution with bias to
`width × height × channels × examples` tensors.

```julia
Conv2D(; input_shape=(28, 28, 1), filter=32, kernel_size=(3, 3),
       padding=0, strides=(1, 1), activation_function=ReLU)
```

`filter` sets the number of output channels. Optional `randomization=false`
starts filters at zero. Pass `precision` to choose the dtype.
