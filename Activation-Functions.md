Pass an activation module as `activation_function`. Available modules are
`None`, `ReLU`, `Sigmoid`, `Softmax`, `tanH`, and `GELU`.

`Softmax` normalizes along the first axis and uses a fused gradient with
`Categorical_Cross_Entropy_Loss`. `Sigmoid` uses a fused gradient with
`Binary_Cross_Entropy_Loss`. `GELU` uses the tanh approximation.
