Pass `SGD(; lr=0.01)` to [TrainingState](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Training).
Use the batch iterator's `batch_size` to choose stochastic, minibatch, or full-batch updates.

Use `SGD(; lr=0.01, momentum=0.9)` to accumulate gradient directions across steps.
Momentum defaults to zero. [Update rule](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html)
