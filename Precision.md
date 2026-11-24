Models and layers default to `Float32`. Pass `precision` to use `Float16`,
`BFloat16`, `Float64`, or `BigFloat` on the CPU. Layers built by a model
inherit its precision. Configured layers keep their own dtype and floating-point
data is converted at layer boundaries as needed.

Float16 and BFloat16 use Float32 for matrix and convolution accumulation,
parameter gradients, and optimizer moments. Set the working bit precision
for BigFloat around initialization and training.

```julia
using DianoiaML

setprecision(BigFloat, 384) do
    model = Sequential(; precision=BigFloat)
    add_layer!(model, Dense; input_shape=(2,), layer_size=1, activation_function=None)
    state = TrainingState(model, Optimizer(:Adam; precision=BigFloat))
    fit!(state, [(ones(BigFloat, 2, 4), zeros(BigFloat, 1, 4))];
         loss_function=Mean_Squared_Error)
end
```

Model files and checkpoints preserve supported dtypes and the bit precision of
individual BigFloat values.
