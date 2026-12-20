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

`SM_ARCH` defaults to `100a` (GB200) in this directory, and every `make` without it builds for
GB200, including the builds that `gate_correctness_full.sh` starts. On B300, run
`export SM_ARCH=103a` first.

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

## Known issue: one test result depends on the GPU

`gate_correctness_full.sh` runs 723 cases. On some GPUs exactly one of them fails,
`H/PARKALIAS_sm_singlewarp_vacuous`. The summary line then shows `FAIL=1`, `FAILED CASES:`
names only this case, the result is `*** BATTERY RED ***`, and `make gate` reports an error.

The case runs a test-only build with a deliberate defect,
`p9_n4_x8y8_t3_sm_ser_o0_L0_m2_PARKALIAS` (`-DRECEM_PARK_ALIAS=1`, SMEM backend). Each warp
normally keeps its inactive state in its own part of shared memory. The defect removes the
per-warp offset, so all four warps write to the same part. Four other cases run this build on
domains that span several warps and expect it to fail; it fails there on every GPU. This case
runs it on a 13x13 domain, where only one warp holds data and the other three write zeros, and
expects it to pass. Whether it passes depends on which warp writes last. That order is decided
by the scheduling on the GPU, not by the arithmetic. On four GPUs of the same model, two passed
(max_rel_err 1.740e-07) and two failed (max_rel_err 6.315e-01, 28 points), each with the same
result on every run.

A failure of this case alone does not concern the kernels: no production kernel is involved,
and every other case gives the same result on every GPU. Any other failing case, or `FAIL`
greater than 1, is a real failure.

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
