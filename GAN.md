### Functionality
`GAN` is Generative Adversarial Network. 

### Usage
`GAN` has to be initialized with a noise generator. 
```julia
GAN(noise_generator)
```

---
`GAN` uses `add_Glayer` for Generator and `add_Dlayer` for Discriminator to add layers seperately. Just like `Sequential`, it provides `Gdef` and `Ddef` to set the size of input data for each layer. 
```julia
GAN.add_Glayer(model::GAN, layer::Any)
GAN.add_Dlayer(model::GAN, layer::Any)
```
`model`: self reference

`layer`: a type of layer with parameters to initialize

---
If the model is used for generation but not training, it requires to be initialized with an extra function before activated. 
```julia
GAN.initialize(model::GAN, mini_batch::Int64)
```
`model`: self reference

`mini_batch`: the batch size of input data

```julia
GAN.activate_Generator(model::GAN)
```
`model`: self reference

`return`: output data

---
`GAN` model can be saved and loaded by using the tools save_GAN and `load_GAN`.
```julia
save_GAN(model::GAN, path::String)
```
`model`: self reference

`path`: path

```julia
load_GAN(path::String, noise_generator::Any)
```
`path`: path of the target model

`noise_generator`: a noise generator

`return`: target model