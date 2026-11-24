Trainable layers default to `Float32`. Set `precision` on a layer or a
`TransformerBlock` to use `Float16`, `BFloat16`, `Float64`, or `BigFloat`.
Composites preserve each child's dtype. Floating-point values are converted
at the receiving layer, and parameter-free reshapes and activations work in
the dtype they receive.

Float16 and BFloat16 use Float32 for matrix and convolution accumulation,
parameter gradients, and optimizer moments. Set BigFloat bit precision
around initialization and training.

GPU training requires a device-supported fixed-width dtype. Use the CPU for
`BigFloat`. [GPU training](https://github.com/SkyWorld117/DianoiaML.jl/wiki/GPU)

```julia
using DianoiaML

setprecision(BigFloat, 384) do
    model = Sequential(Dense(2, 1; precision=BigFloat))
    state = TrainingState(model, Adam(; lr=big"0.001"))
    fit!(state, [(ones(BigFloat, 2, 4), zeros(BigFloat, 1, 4))]; loss=MeanSquaredError())
end
```

Checkpoints preserve the dtype and bit precision of individual BigFloat values.
