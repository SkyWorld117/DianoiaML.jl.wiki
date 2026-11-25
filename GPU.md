Move the model before creating its training state. Keep batches on the device
to reuse them across epochs. Install `OpenCL` in the active Julia environment
with `import Pkg; Pkg.add("OpenCL")` and use a compatible GPU driver.

```julia
using DianoiaML, OpenCL

device = first(d for p in cl.platforms() for d in cl.available_devices(p, :gpu))
cl.device!(device)
backend = OpenCLBackend()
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

GPUArrays supplies the array interface and OpenCL connects it to the GPU.
The kernels use KernelAbstractions and AcceleratedKernels. Available
precisions depend on the driver. Use Float32 or Float64 on the tested RTX 5090.
Its OpenCL driver lacks Float16 support, and the OpenCL Julia compiler lacks
BFloat16 support.

From a checkout, initialize the development environment, add `OpenCL`,
`GPUArrays`, and `KernelAbstractions` to it, and run
`julia --project=.julia-env test/gpu.jl`.

## Precompilation

Run `Pkg.precompile()` in the GPU environment with the device visible to Julia.
The workload precompiles host code for convolutional training in the supported
precisions and a Float32 Transformer. OpenCL compiles device kernels on first
use in each Julia session.
