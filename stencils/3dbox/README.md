# stencils/3dbox

3D box stencil of radius 1 (27 points) or 2 (125 points). The kernel streams along z. The
paper evaluates radius 1.

## Build

```bash
export CUDA_HOME=/path/to/cuda
make SM_ARCH=100a        # GB200; SM_ARCH=103a for B300
make regs                # registers and spill bytes of every binary
make sass                # SASS listings
make voids               # configurations that are not used, and why
```

`SM_ARCH` defaults to `100a` (GB200) in this directory, and every `make` without it builds for
GB200, including `make gate`. On B300, run `export SM_ARCH=103a` first.

`make voids` prints one line per configuration. The `VOID-A` lines are refused at compile time
by a `static_assert`. The `VOID-R` lines compile; they are listed with their register use and
are not measured.

## Run

```bash
./build/<binary> <nx> <ny> <nz> <mode> <reps> <T> <pad> <cset> [cseed] [iseed]
```

The arguments and the common parameters are described in the top-level README.

Besides `check`, `impulse`, `bench` and `anchor`, the harness has `ewcheck`, `ewbench` and
`ewanchor`. They run on an exact-fill domain that the harness derives from the configuration.

`RECEM_OPFORM` is 0 or 4 in this tree. Form 4 packs two FP32 cells into one `fma.rn.f32x2`
and needs `RECEM_RAD=1`, `RECEM_RTX=2` and FP32.

## Tests

```bash
make gate                # builds, then runs gate_correctness_full.sh
make audit               # SASS checks (gate_effective_sass.sh), no GPU
make exitaudit           # source checks on the exit path of the kernel
./measure_anchor.sh      # timed runs of the tree
```
