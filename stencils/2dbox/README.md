# stencils/2dbox

2D box stencil. The kernel streams along y. The paper evaluates radius 1 (9 points).

## Build

```bash
export CUDA_HOME=/path/to/cuda
make SM_ARCH=100a        # GB200; SM_ARCH=103a for B300
make perf                # the configurations used for timing
make regs                # registers and spill bytes of every binary
make sass                # SASS listings
make voids               # configurations that must be refused at compile time
```

## Run

```bash
./build/<binary> <nx> <ny> <mode> <reps> <T> <pad> <cset> [cseed] [iseed]
```

The arguments and the common parameters are described in the top-level README.

In 2D, y is also the stream axis. `RECEM_RTY` is the number of rows the stream advances at a
time, and the window a thread holds is `2*RECEM_RAD + RECEM_RTY` rows. `RECEM_T` can be 2 to 16.
`RECEM_OPFORM` is 0 or 4.

## Tests

```bash
./gate_correctness_full.sh       # also: make gate
./gate_functional_harness.sh     # runs the timing modes once
make audit                       # SASS checks (gate_effective_sass.sh), no GPU
```

## Timing scripts

```bash
./measure_row.sh <device> <tag> <binary> <mode> <nx> <ny> <reps> <T> <cset> [extra...]
./gate_effective_ledger.sh [ledger.tsv]      # checks the rows of a ledger
./analyze_ledger_report.sh                   # tables from a ledger
[RECEM_GPU=<n>] ./gate_effective_reproduce_champions.sh [device]
./analyze_occupancy_estimate.sh --tuple RAD RTX RTY T NWARP [OPFORM] [PIPELINE_UNROLL] [YSEG]
```

`measure_row.sh` times one configuration and appends a row to the ledger, a TSV file with the
device, the SM clock and the timed spans of every measurement.
`analyze_occupancy_estimate.sh` estimates the CTAs per SM of a REG and TMEM pair before the
pair is built.
