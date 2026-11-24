Move the model before creating its training state. Keep batches on the device
to reuse them across epochs. For an NVIDIA GPU, install `CUDACore` in the active
Julia environment with `import Pkg; Pkg.add("CUDACore")`.

```julia
using CUDACore, DianoiaML

backend = CUDABackend()
model = to_device(backend, Sequential(Dense(1, 1)))
x = to_device(backend, Float32[0 1 2])
y = 2f0 .* x
state = TrainingState(model, AdamW())
fit!(state, batches(x, y; batch_size=3); loss=MeanSquaredError())
predictions = predict(model, x)
```

Use `Array(predictions)` to read results on the CPU. Checkpoints can be saved from
either device and loaded into a matching model on either device. Parameter-free
models run on the device of their inputs.

The kernels use KernelAbstractions and AcceleratedKernels. The GPU test suite
uses CUDACore to access the local NVIDIA device. From a repository checkout,
run `julia --project=.julia-env test/gpu.jl` after initializing the development
environment and adding `CUDACore` and `KernelAbstractions` to it.

## Precompilation

With CUDACore 6.4 or newer, run `Pkg.precompile()` in the GPU environment with
the device visible to Julia. The workload caches kernels for convolutional
training in Float16, BFloat16, Float32, and Float64, plus a Float32 Transformer.
