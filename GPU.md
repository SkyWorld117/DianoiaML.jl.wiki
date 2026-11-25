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
CUDACore 6.5+ and AMDGPU can replay fixed-shape GPU commands after warmup.
oneAPI.jl 2.10 also uses native Level Zero graphs when the driver and loader
provide the Record and Replay Graph extension. Metal.jl 1.12.1 uses indirect
compute command buffers on supported devices. The Intel and Metal adapters
cover Float32 Dense layers and nested Sequential models of those layers.
Training replay there supports mean squared and quadratic loss and up to 512
columns per Dense layer.

Optimizer updates and clipping run each step. Active dropout, indexed
validation, and workloads outside a backend's capture support use ordinary
launches. Pass `replay=false` to keep workspace reuse without native replay.
To test that native replay actually engages, run
`julia --project=.julia-env test/gpu.jl oneapi --replay` or use `metal`.
