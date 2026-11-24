`MaxPooling2D(; input_shape, pool_size, strides=pool_size, precision=Float32)`
takes the maximum over spatial windows. `pool_size` and `strides` are pairs
of positive integers. Each channel and example is pooled independently.
Large batches can use Julia threads across examples.
