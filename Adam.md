`Adam.fit` defaults to `α=0.001`, `epochs=20`, `batch=32`,
`β₁=0.9`, `β₂=0.999`, and `ϵ=1e-8`. See
[training](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Training#array-based-training) for shared arguments.
Use `Optimizer(:Adam)` with TrainingState to retain moments across calls.
