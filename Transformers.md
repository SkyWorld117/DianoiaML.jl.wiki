`TransformerBlock(width; heads, hidden_size=4width, causal=false, dropout=0)`
combines pre-norm self-attention and feed-forward residual branches.
`LayerNorm(width)` normalizes features and `GELU()` uses the tanh approximation.

```julia
using DianoiaML

model = Sequential(TransformerBlock(32; heads=4, causal=true, dropout=0.1),
                   TransformerBlock(32; heads=4, causal=true, dropout=0.1),
                   Dense(32, 8))
state = TrainingState(model, Adam(); seed=42)
inputs = rand(Float32, 32, 16, 4)
targets = rand(Float32, 8, 16, 4)
fit!(state, [(inputs, targets)]; loss=MeanSquaredError())
```

Use `features × tokens × examples` tensors with positional information added
as needed. Token lengths can vary. With `causal=true`, each token attends to
itself and earlier tokens. Pass `(features, key_mask)` to a block or attention
layer for padding. A true Boolean mask entry allows that key. The mask shape
is `(tokens, examples)`. Use [Graph](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Graphs) to pass one mask to several
blocks and a masked loss to exclude padded query positions.

`Attention(32; context_features=64, heads=4)` supports cross-attention with
`(query, context)` or `(query, context, key_mask)`.
