The package is now registered in [General](https://github.com/JuliaRegistries/General). To install the package, simply type the following code in either REPL or a `.jl` file then execute it: 
```julia
using Pkg
Pkg.add("DianoiaML")
```
You can also press `]` in REPL to activate `Pkg` directly and install the package with the following command:
```julia
add DianoiaML
```

This package is dependent on [HDF5.jl](https://github.com/JuliaIO/HDF5.jl), [LoopVectorization.jl](https://github.com/JuliaSIMD/LoopVectorization.jl) and [CheapThreads.jl](https://github.com/JuliaSIMD/CheapThreads.jl), please make sure that these two packages are installed properly. 