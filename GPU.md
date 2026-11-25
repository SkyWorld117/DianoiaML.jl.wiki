Install and load the runtime for your GPU in the active Julia environment.

| Device | Julia package | Backend name |
| --- | --- | --- |
| NVIDIA | `CUDACore` | `:cuda` |
| AMD | `AMDGPU` | `:amd` |
| Intel | `oneAPI` | `:oneapi` |
| Apple silicon | `Metal` | `:metal` |

```julia
using DianoiaML, CUDACore

backend = gpu_backend(:cuda)
model = to_device(backend, Sequential(Dense(1, 1)))
x = to_device(backend, Float32[0 1 2])
y = 2f0 .* x
state = TrainingState(model, AdamW())
fit!(state, batches(x, y; batch_size=3); loss=MeanSquaredError())
predictions = Array(predict(model, x))
```

Move the model before creating its training state and keep batches on the
device across epochs. The model and training code work with any of the
listed backends. Float32 is the default. Other precisions depend on the
device and runtime. Metal has no Float64 support.

From a checkout, run `scripts/init_env.sh`, then add your runtime and
`KernelAbstractions` to `.julia-env`. For example, run
`julia --project=.julia-env test/gpu.jl amd --smoke` for a small AMD test.
Use `cuda`, `amd`, `oneapi`, or `metal` and omit `--smoke` for the full suite.

For CUDA precompilation, run `Pkg.precompile()` with the GPU visible.
CUDACore 6.4+ caches kernels for convolutional training in Float16, BFloat16,
Float32, and Float64, plus a Float32 Transformer.

[`prepare`](Training#repeated-batches) reuses workspaces on every backend.
CUDACore 6.5+ and AMDGPU can also replay fixed-shape GPU commands after warmup.
oneAPI and Metal submit kernels through their usual runtime queues. Training
replay records forward and backward passes. Optimizer updates and clipping
still run every step. Active dropout and indexed loss or embedding validation
use ordinary launches. Pass `replay=false` to keep workspace reuse without
native replay.
