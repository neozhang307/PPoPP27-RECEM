# stencils/3dpoisson

3D Poisson stencil: 19 points at radius 1, the 3x3x3 box without its 8 corners. The kernel
streams along z. `config.h` holds the offsets and the coefficients.

## Build

```bash
export CUDA_HOME=/path/to/cuda
make SM_ARCH=100a        # GB200; SM_ARCH=103a for B300
make regs                # registers and spill bytes of every binary
make sass                # SASS listings
make voids               # configurations that are not used, and why
```

`SM_ARCH` defaults to `100a` (GB200) in this directory, and every `make` without it builds for
GB200, including the builds that `gate_correctness_full.sh` starts. On B300, run
`export SM_ARCH=103a` first.

`make voids` prints one line per configuration. The `VOID-A` and `VOID-E` lines are refused at
compile time by a `static_assert` or an `#error`. The `COMPILE-ONLY` line must compile. The
`VOID-R` lines compile; they are listed with their registers and spill bytes and are not
measured.

## Run

```bash
./build/<binary> <nx> <ny> <nz> <mode> <reps> <T> <pad> <cset> [cseed] [iseed]
```

The arguments and the common parameters are described in the top-level README.

The harness also has `ewcheck`, `ewbench` and `ewanchor`, which run on an exact-fill domain
derived from the configuration.

Parameters of this tree only:

| macro | meaning |
|---|---|
| `RECEM_TM_SEG` | TMEM allocation mode: 0 = one allocation, 1 = greedy packing of the tiers, 2 = one equal allocation per member |
| `RECEM_O4_WIN` | with `RECEM_OPFORM=4`: 0 builds the pair windows of all rows first, 1 builds and consumes them row by row |

`RECEM_OPFORM` is 0 or 4. Form 4 uses `fma.rn.f32x2` and needs `RECEM_RTX=2` and FP32.

## Tests

```bash
make gate                # builds, then runs gate_correctness_full.sh
make audit               # SASS checks (gate_effective_sass.sh), no GPU
make exitaudit           # source checks on the exit path of the kernel
make configtie           # checks the kernel against config.h
./gate_correctness_batch.sh batch        # the same cases with one process per configuration
./gate_effective_sass_identity.sh <git-ref>   # compares the SASS with the build of another commit
```
