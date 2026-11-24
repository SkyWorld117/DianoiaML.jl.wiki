Use Julia 1.13 or newer. Install DianoiaML in your project environment.

```julia
import Pkg
Pkg.add("DianoiaML")
```

## Development

Run these commands from a checkout of the package.

```sh
./scripts/init_env.sh
JULIA_DEPOT_PATH="$PWD/.julia-env/depot:" OPENBLAS_NUM_THREADS=1 \
  julia --project=.julia-env --threads=8 -e 'using Pkg; Pkg.test("DianoiaML")'
```

The script creates the ignored `.julia-env/` environment. Use the same project
and depot for development. Julia precompiles a small CPU convolution training
workload for each supported dtype when it builds the package cache.

The wiki lives in the `docs` submodule. Run `git submodule update --init docs`
from the package checkout to get its files.
