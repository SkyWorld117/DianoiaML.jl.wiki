`Conv2D` takes channel dimensions. Inputs use
`width × height × channels × examples`.

```julia
Conv2D(1, 32; kernel_size=(3, 3), padding=0, stride=(1, 1), activation=ReLU())
```

Set `precision` to choose the dtype and `randomization=false` for zero filters.
