`oneHot(labels, depth, index; on_value=1, off_value=0, precision=Float32)`
encodes integer labels. The `index` dictionary maps labels to 1-based rows.
The result has shape `depth × examples`.

See [training checkpoints](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Training#checkpoints) for `state_dict`,
`load_state!`, `save_checkpoint`, and `load_checkpoint!`. See
[Sequential](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Sequential) and [GAN](https://github.com/SkyWorld117/DianoiaML.jl/wiki/GAN) for architecture files.
