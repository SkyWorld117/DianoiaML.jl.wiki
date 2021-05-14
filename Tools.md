### One Hot
`oneHot` encodes the dataset to fit the design of the sequential network. 
```julia
oneHot(input::Array{Int64}, depth::Int64, dict::Dict; on_value::Float32=1.0f0, off_value::Float32=0.0f0)
```
`input`: the number to be encoded

`depth`: the total number of all possible outputs

`dict`: a dictionary that describes which index `input` should be. 

`on_value`: the value for activated sign, default `1.0f0`

`off_value`: the value for deactivated sign, default `0.0f0`