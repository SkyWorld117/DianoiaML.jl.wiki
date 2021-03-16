The package is now registered in [General](https://github.com/JuliaRegistries/General). To install the package, simply type the following code in either REPL or a `.jl` file then execute it: 
```julia
using Pkg
Pkg.add("YisyAIFramework")
```
You can also press `]` in REPL to activate `Pkg` directly and install the package with the following command:
```julia
add "YisyAIFramework"
```

This package is dependent on [HDF5.jl](https://github.com/JuliaIO/HDF5.jl) and [LoopVectorization.jl](https://github.com/chriselrod/LoopVectorization.jl), please make sure that these two packages are installed properly. 