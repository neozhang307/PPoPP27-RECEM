# RECEM

Code of the PPoPP '27 paper "Pushing the Stencil Frontier with Repurposed Tensor Memory".

RECEM (Register-Centered Execution Model) keeps the active working set of a kernel in
registers and moves the inactive but live state to a second memory. On NVIDIA Blackwell GPUs
this memory can be Tensor Memory (TMEM), which CUDA cores reach through the `tcgen05`
instructions. The repository holds the TMEM microbenchmarks of the paper and its temporally
blocked stencil kernels. Each kernel can hold the inactive state in registers (REG), in TMEM
or in shared memory (SMEM).

## Layout

| path | content |
|---|---|
| `microbench/` | latency and throughput of TMEM, shared memory and warp shuffle |
| `stencils/2dstar`, `2dbox`, `3dstar`, `3dbox`, `3dpoisson` | the stencil kernels, one directory per stencil family |
| `stencils/compare/` | the harness used for the comparison with other systems |
| `stencils/autotune/` | exhaustive search over the kernel parameters |
| `configs/` | the configurations behind the results in the paper |
| `common/` | a header used by `stencils/3dpoisson` |

## Requirements

- An NVIDIA Blackwell GPU: `sm_100a` (B200, GB200) or `sm_103a` (B300).
- CUDA 13. We used the NVIDIA HPC SDK 26.3.
- A C++17 host compiler with OpenMP, bash and Python 3.

Code that uses `tcgen05` is compiled with the long form
`-gencode arch=compute_100a,code=sm_100a` (`compute_103a,code=sm_103a` for B300). The short
form `-arch=sm_100a` does not work.

The Makefiles read the toolkit path from `CUDA_HOME` and the target from `SM_ARCH`. The default
target is `100a` (GB200) in the five stencil directories and `103a` (B300) in
`stencils/compare` and in `microbench/`, where `shuffle/throughput` takes `100` or `103`
without the `a`. On B300, run `export SM_ARCH=103a` before working in a stencil directory, so
that every build there targets B300, also the builds that `make gate` and some test scripts
start. The search in `stencils/autotune` reads its target from `RECEM_SM_ARCH` instead, which
also defaults to `100a`.

## Build and run

One binary is one configuration. Every parameter is a `-DRECEM_*` macro.

```bash
export CUDA_HOME=/path/to/cuda
cd stencils/3dstar && mkdir -p build
$CUDA_HOME/bin/nvcc -O3 -std=c++17 -Xptxas -v --expt-relaxed-constexpr -Xcompiler -fopenmp \
    -gencode arch=compute_100a,code=sm_100a \
    -DRECEM_F64=0 -DRECEM_RAD=1 -DRECEM_T=6 -DRECEM_NWARP=12 -DRECEM_RTX=2 -DRECEM_RTY=4 \
    -DRECEM_RTZ=5 -DRECEM_TMA_DEPTH=5 -DRECEM_ZSEG=123 -DRECEM_BUF=0 -DRECEM_SCHED=0 \
    -DRECEM_OPFORM=2 -DRECEM_MINCTA=1 -DRECEM_TM_SHAPE_NUM=32 -DRECEM_PIPELINE_UNROLL=0 \
    main.cu -o build/tbs -lcuda -lgomp

./build/tbs 512 512 512 check 1 6 0 asym     # compare with the FP64 CPU reference
./build/tbs 512 512 512 bench 20 6 0 asym    # timed run
```

This is the TMEM configuration of the 3D star r1 stencil in FP32. The arguments are

```
<nx> <ny> [<nz>] <mode> <reps> <T> <pad> <cset> [cseed] [iseed]
```

| argument | meaning |
|---|---|
| `mode` | `check`: compare with an FP64 CPU reference, tolerance 1e-5 in FP32 and 1e-12 in FP64. `impulse`: single-impulse test. `bench`: timed run. `anchor`: timed run with warm-up and the median of several spans |
| `reps` | number of launches per timed span |
| `T` | must equal the `RECEM_T` of the binary |
| `pad` | 0 |
| `cset` | coefficient set, for example `asym`, `rand`, `unit` or `config` |
| `cseed`, `iseed` | seeds of the coefficients and of the input |

The timed modes print the rate in GCells*step/s, which is the GStencil/s of the paper.

## Parameters

| macro | meaning |
|---|---|
| `RECEM_BUF` | backend that holds the inactive state: 2 = REG, 0 = TMEM, 1 = SMEM |
| `RECEM_F64` | 0 = FP32, 1 = FP64 |
| `RECEM_RAD` | stencil radius |
| `RECEM_T` | temporal depth, the number of time steps per pass: 2 to 8 in 3D, 2 to 16 in 2D |
| `RECEM_NWARP` | warps per CTA: 4, 8, 12 or 16 |
| `RECEM_RTX`, `RECEM_RTY`, `RECEM_RTZ` | tile shape: grid points per thread along x, y and z. `RECEM_RTZ` exists in 3D only |
| `RECEM_ZSEG`, `RECEM_YSEG` | length of the stream segment of one CTA, along z in 3D and along y in 2D |
| `RECEM_SCHED` | schedule of the transfers: 0 = SER, 1 = BAT, 2 = SERX, 3 = FUL |
| `RECEM_TM_SHAPE_NUM` | transfer width: the `.x8`, `.x16` or `.x32` form of `tcgen05.ld` and `tcgen05.st` |
| `RECEM_TMA_DEPTH` | depth of the input queue in shared memory |
| `RECEM_OPFORM` | form of the multiply-add tree of one grid point |
| `RECEM_PIPELINE_UNROLL`, `RECEM_TEMPORAL_UNROLL` | 1 unrolls the stream phases or the temporal tiers, 0 keeps one loop body |
| `RECEM_MINCTA` | CTAs per SM passed to `__launch_bounds__` |

A value outside the supported range stops the compilation with a message. The README of each
tree lists the parameters that exist only there.

## Configurations of the paper

`configs/paper_configs.tsv` lists the 80 RECEM configurations behind the comparison figures,
each with its full flag vector. `configs/commands.sh <cfgtag>` prints the build and run
commands of one of them. See `configs/README.md`.

## Tests

Every tree has `gate_correctness_full.sh`. It runs the test configurations of the tree over
several domain sizes, input seeds and coefficient sets against the FP64 CPU reference.
`make voids` compiles configurations that are not used and prints one line for each: the
`static_assert` or `#error` that refuses it at compile time or, for one that compiles, its
register count and spill bytes. The README of each tree says which lines to expect. `make regs`
prints the register count and the spill bytes of every binary. A configuration that spills
registers is not measured.

## Citation

Pushing the Stencil Frontier with Repurposed Tensor Memory. PPoPP 2027.

## License

MIT. See `LICENSE`.
