`Attention` implements multi-head scaled dot-product attention on
`features × tokens × examples` tensors. `LayerNorm` learns per-feature scale
and bias. `GELU` uses the tanh approximation. A `TransformerBlock` composes
pre-normalized attention and feed-forward residual branches.

```julia
using DianoiaML

model = Sequential()
add_layer!(model, TransformerBlock; input_shape=(32, 16), heads=4, causal=true, dropout=0.1)
add_layer!(model, TransformerBlock; heads=4, causal=true, dropout=0.1)
add_layer!(model, Dense; layer_size=8, activation_function=None)

state = TrainingState(model, Optimizer(:Adam); seed=42)
inputs = rand(Float32, 32, 16, 4)
targets = rand(Float32, 8, 16, 4)
fit!(state, [(inputs, targets)]; loss_function=Mean_Squared_Error)
```

Pass embedded features with any positional information your task needs.
Token lengths may vary between batches. With `causal=true`, self-attention
looks at the current and earlier tokens. With `padding_mask=true`, pass
`(features, key_mask)`. The Boolean key mask has shape `(tokens, examples)`
and `true` marks a visible key. Wire the same mask to several blocks through
[Graph](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Graphs). Use a masked objective to exclude padded queries
from the loss.

For cross-attention, use
`Attention(; input_shape=(32, 16), context_shape=(64, 24), heads=4)`
with `(query, context)`. Append a Boolean context-key mask when
`padding_mask=true`. Use [checkpoints](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Training#checkpoints) for graphs
with cross-attention or padded blocks.
