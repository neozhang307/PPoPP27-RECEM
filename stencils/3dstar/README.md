# stencils/3dstar

3D star stencil of radius 1 to 4 (7, 13, 19 and 25 points). The kernel streams along z.

## Build

```bash
export CUDA_HOME=/path/to/cuda
make SM_ARCH=100a        # GB200; SM_ARCH=103a for B300
make regs                # registers and spill bytes of every binary
make sass                # SASS listings
make voids               # probes of the TMEM limits, see below
```

`make` builds the test configurations of the Makefile into `build/`. The top-level README
shows how to build a single configuration with nvcc.

`SM_ARCH` defaults to `100a` (GB200) in this directory, and every `make` without it builds for
GB200, including `make gate`. On B300, run `export SM_ARCH=103a` first.

`make voids` compiles seven probe configurations and prints one line for each:

- the start of the `static_assert` message that refuses it at compile time, or
- `*** NOT REFUSED: compiles - Used <n> registers, 0 spills` if it compiles, or
- `*** NOT REFUSED: compiles - Used <n> registers, VOID-R <bytes>` if it compiles but spills
  registers. A configuration that spills is not measured.

Three probes, `n16_r3t2_tm_seg`, `n16_r4t2_tm_seg` and `n16_r4t2_tm_seg_pk`, are refused: their
total TMEM claim per CTA exceeds 480 columns. The other four are expected to print
`NOT REFUSED`: `n12_r1_t6_y4` and `n16_r1_t4_y4` compile without spills, and `n12_r2_t3_y4` and
`n12_r2_t2_y8` compile with spills. `n12_r1_t6_y4`, `n12_r2_t3_y4` and `n12_r2_t2_y8` were
refused before the kernel split its TMEM allocation into several smaller ones;
`n16_r1_t4_y4` fits without the split. The four stay in the list as a record of what the split
changed. `make voids` exits with status 0 in all cases. It keeps the compiler output of each
probe, with the full message, in `build/void_<probe>.log` and compiles a probe again only when
`main.cu`, `kernel.cuh` or the Makefile change.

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
