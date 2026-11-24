Use `Identity()`, `ReLU()`, `Sigmoid()`, `Softmax()`, `Tanh()`, or `GELU()`
as standalone layers or through the `activation` keyword on Dense and
convolution layers. Softmax normalizes the first axis. GELU uses the tanh
approximation.

For classification from raw scores, choose [a loss from logits](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Loss-Functions).
