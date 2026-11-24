Pass `RMSProp(; lr=0.01, rho=0.99, epsilon=1e-8)` to
[TrainingState](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Training).
It scales each update by the root of a running average of squared gradients.
`rho` controls that average. [Update rule](https://docs.pytorch.org/docs/stable/generated/torch.optim.RMSprop.html)
