# stencils/3dstar

3D star stencil of radius 1 to 4 (7, 13, 19 and 25 points). The kernel streams along z.

## Build

```bash
export CUDA_HOME=/path/to/cuda
make SM_ARCH=100a        # GB200; SM_ARCH=103a for B300
make regs                # registers and spill bytes of every binary
make sass                # SASS listings
make voids               # configurations that must be refused at compile time
```

`make` builds the test configurations of the Makefile into `build/`. The top-level README
shows how to build a single configuration with nvcc.

## Run

```bash
./build/<binary> <nx> <ny> <nz> <mode> <reps> <T> <pad> <cset> [cseed] [iseed]
```

The arguments and the common parameters are described in the top-level README.

Parameter of this tree only: `RECEM_HALO_PACK` (0 or 1) packs the rows of the halo ring.

## Tests

```bash
make gate                # builds, then runs gate_correctness_full.sh on every test configuration
[RECEM_GPU=<n>] ./gate_correctness_full.sh <binlist-file> <outdir>
```

The test covers at least three domain sizes, two input seeds, four coefficient sets and the
impulse test.
