Build the generator before the discriminator. The noise function returns one
sample per call. Training creates real and fake targets internally. Use a
single sigmoid output or two discriminator outputs ordered fake, real.
The array-based trainer takes an output array with the same number of examples.

```julia
using DianoiaML

noise() = randn(Float32, 2)
model = GAN(noise)
model.add_Glayer(model, Dense; input_shape=(2,), layer_size=4, activation_function=None)
model.add_Dlayer(model, Dense; layer_size=1, activation_function=Sigmoid)

real_samples = randn(Float32, 4, 32)
SGD.fit(; model, input_data=real_samples, output_data=zeros(Float32, 1, 32),
        loss_function=Binary_Cross_Entropy_Loss, monitor=Absolute, epochs=1, batch=8)

initialize!(model, 8)
generated = model.activate_Generator(model)
```

Save with `save_GAN(model, path)` and reload with `load_GAN(path, noise)`.
For [MNIST images](https://github.com/SkyWorld117/DianoiaML.jl/wiki/MNIST),
flatten each image and set the generator output size to 784.
