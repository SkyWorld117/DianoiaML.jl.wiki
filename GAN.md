Compose an ordinary generator and discriminator with `GAN`. The GAN state
gives each model its own optimizer. Training uses real batches and constructs
real and fake targets internally. The default loss expects one discriminator
logit. For two outputs ordered fake and real, use `loss=CrossEntropyWithLogits()`.

```julia
using DianoiaML

model = GAN(Sequential(Dense(2, 4)), Sequential(Dense(4, 1)))
noise(rng, count) = randn(rng, Float32, 2, count)
state = GANState(model; noise, generator_optimizer=Adam(), discriminator_optimizer=Adam())
real_samples = randn(Float32, 4, 32)
fit!(state, batches(real_samples; batch_size=8))

generated = generate(model, randn(Float32, 2, 8))
```

Use `save_checkpoint` and `load_checkpoint!` to resume both optimizers and the
noise stream. For [MNIST images](https://github.com/SkyWorld117/DianoiaML.jl/wiki/MNIST),
flatten each image and set the generator output size to 784.
