# stencils/2dstar

2D star stencil. The kernel streams along y. The paper evaluates radius 1 (5 points).

## Build

```bash
export CUDA_HOME=/path/to/cuda
make SM_ARCH=100a        # GB200; SM_ARCH=103a for B300
make regs                # registers and spill bytes of every binary
make sass                # SASS listings
make voids               # configurations that must be refused at compile time
make champions           # the best REG and TMEM configurations of this tree
```

## Run

```bash
./build/<binary> <nx> <ny> <mode> <reps> <T> <pad> <cset> [cseed] [iseed]
```

The arguments and the common parameters are described in the top-level README.

In 2D, y is also the stream axis. `RECEM_RTY` is the number of rows the stream advances at a
time, and the window a thread holds is `2*RECEM_RAD + RECEM_RTY` rows. `RECEM_T` can be 2 to 16.

## Tests

```bash
./gate_correctness_full.sh [--no-build] [--quick]     # also: make gate
./gate_functional_harness.sh     # runs the timing modes once
make audit                       # SASS checks (gate_effective_sass.sh), no GPU
./analyze_ptxas_bill.sh          # registers, spill bytes and shared memory per configuration
```

`experiment/st_capture` is a probe for one property of `tcgen05.st`: whether it reads its
source registers when it is issued or later.
