`TConv2D` takes the same arguments as [Conv2D](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Conv2D).
It inserts zeros according to `strides`, pads the expanded input, then applies
the kernel. For one spatial axis, the output size is
`(input - 1) * stride + 2 * padding - kernel + 2`.
