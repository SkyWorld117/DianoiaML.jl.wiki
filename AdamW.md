Pass `AdamW(; lr=0.001, weight_decay=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8)`
to [TrainingState](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Training).
It applies decay directly to each trainable parameter using that parameter's
learning rate. The Adam moments track the loss gradient.
[Update rule](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)
