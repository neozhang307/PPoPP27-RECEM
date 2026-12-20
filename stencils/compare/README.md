# stencils/compare

Harness used for the comparison with other systems. It times the RECEM kernels under the
measurement rules of the baselines.

Each binary includes the unmodified `main.cu` of a tree, with `main` renamed, and adds the
timing loop of `compare_engine.cuh`. `make sassid` checks that the device code is identical to
the tree's own build with the same flags.

## Measurement

- One invocation advances `RECEM_T` time steps. The harness repeats it R times per sample to
  reach the sample length. The state is reset outside the timed region.
- Timing uses CUDA events. The warm-up is at least 5 batches and at least 1 s. Then 15 samples
  of at least 0.1 s are taken, and the reported rate is their median.
- Only the requested domain is credited: 16384^2 in 2D and 512^3 in 3D by default. The
  allocation is the credited extent plus `2*RAD*T` per axis. Padding and the border lost to
  temporal blocking get no credit.
- The `check` mode of the tree runs first, with the same configuration, domain and
  coefficients. If it fails, nothing is measured.

## Build and run

```bash
make SM_ARCH=103a -j10 all        # the five harness binaries and their reference builds
make SM_ARCH=103a sassid          # device-code identity
make regs                         # registers and spill bytes

./build/c_3dstar_default
./build/c_2dstar_default 16384 16384 --tsv=compare.tsv --die-label=gpu0

make SM_ARCH=103a CFG_NAME=r2t2 CFG_FLAGS="-DRECEM_RAD=2 -DRECEM_T=2 -DRECEM_RTY=4 -DRECEM_RTZ=6" pair_3dstar
```

`SM_ARCH` defaults to `103a` (B300) in this directory; use `SM_ARCH=100a` for B200/GB200.
`configs/commands.sh` prints these commands for the configurations of the paper.

With `--tsv`, each run appends one row: the time of every sample, the median and the spread,
the credited volume, the host name, the PCI bus id, the SM count and the SM clock before and
after the samples.
