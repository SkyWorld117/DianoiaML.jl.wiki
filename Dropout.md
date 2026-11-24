`Dropout(; input_shape, rate, precision=Float32)` drops a fraction of
activations during training and scales the survivors. Set `0 ≤ rate < 1`.
Model inference disables dropout. Set `seed` on
[TrainingState](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Training#training-state) for a reproducible stream.
