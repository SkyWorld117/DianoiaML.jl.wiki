### flatten
`flatten` is a function that flats input data to fit the design of the sequential network. 
```julia
flatten(Dataset::Any, batch_dim::Int64)
```
`Dataset`: dataset

`batch_dim`: the dimension of batch size. 

### One_Hot
`One_Hot` encodes the dataset to fit the design of the sequential network. 
```julia
One_Hot(input::Array{Int64}, depth::Int64, dict::Dict; on_value::Float32=1.0f0, off_value::Float32=0.0f0)
```
`input`: the number to be encoded, default `1.0f0`

`depth`: the total number of all possible outputs, default `0.0f0`

`dict`: a dictionary that describes which index it should be. 

`on_value`: the value for activated sign

`off_value`: the value for deactivated sign