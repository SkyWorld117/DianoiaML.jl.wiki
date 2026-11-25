These constructors initialize trainable models. Use `to_device`, `TrainingState`,
and `fit!` as you would with any other model.

| Constructor | Task | Input and target shapes |
| --- | --- | --- |
| `ResNet18(3, 10)` | Image classification | Images use width × height × channels × batch. Targets are one class ID per image. |
| `UNet(3, 3)` | Semantic segmentation | Images use width × height × channels × batch. Targets use width × height × batch. The default four levels require spatial sizes divisible by 8. |
| `GPT(4096)` | Next-token prediction | Input and next-token IDs use tokens × batch. The default context length is 128. |
| `NBEATS(96, 24)` | Univariate forecasting | Inputs use lookback × batch and targets use horizon × batch. |

Use `IndexedCrossEntropyWithLogits()` with one-based labels for ResNet-18,
U-Net, and GPT. Their logits place the class or vocabulary axis first.
Use `MeanSquaredError()` for N-BEATS. GPT takes token IDs from your tokenizer
and trains on the same sequences shifted by one position.

```julia
using DianoiaML, CUDACore

backend = gpu_backend(:cuda)
model = to_device(backend, ResNet18(3, 10))
x, y = to_device(backend, (randn(Float32, 64, 64, 3, 4), Int32[1, 3, 5, 7]))
state = TrainingState(model, AdamW())
fit!(state, batches(x, y; batch_size=4); loss=IndexedCrossEntropyWithLogits())
```

ResNet-18 uses a compact stem. U-Net uses same-padding and nearest-neighbor
upsampling with learned projections. GPT uses learned token and position
embeddings and causal attention. N-BEATS uses the generic learned basis.
[ResNet](https://arxiv.org/abs/1512.03385) ·
[U-Net](https://arxiv.org/abs/1505.04597) ·
[GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) ·
[N-BEATS](https://arxiv.org/abs/1905.10437)
