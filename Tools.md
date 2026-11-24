`oneHot(labels, depth, index; on_value=1, off_value=0, precision=Float32)`
encodes integer labels. The `index` dictionary maps labels to 1-based rows.
The result has shape `depth × examples`.

Use `state_dict` and `load_state!` for parameter snapshots. See
[training checkpoints](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Training#checkpoints) to resume training.
