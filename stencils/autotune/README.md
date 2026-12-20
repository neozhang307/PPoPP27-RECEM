# stencils/autotune

Exhaustive search over the parameters of the stencil kernels.

A plan file declares the search space. The search has two stages.

1. Stage A compiles every configuration of the plan, on the CPU only, and records whether it
   is legal. A configuration is dropped when a `static_assert` of the kernel refuses it or
   when ptxas reports register spills.
2. Stage B runs every legal configuration on the GPU and records its rate.

`rank.sh` then keeps the N fastest configurations per tree, precision, radius, backend and
schedule.

```bash
export CUDA_HOME=/path/to/cuda
export RECEM_SM_ARCH=103a    # B300; the default is 100a (B200/GB200)
./bruteforce/campaign.sh plans/p1_geometry_3d_fp32.plan <outdir> "0" 48   # GPUs, parallel compiles
./bruteforce/stage_a_legality.sh <plan-file> <outdir> [parallel]          # stage A only
./bruteforce/stage_b_bench.sh <outdir> "0 1" 48                           # stage B on a finished stage A
./bruteforce/rank.sh <outdir>/bench.tsv [N]                               # default N = 10
./killsafe.sh <outdir>                                                    # stops a running search
```

Both stages resume from their output files when they are started again.

Both stages compile for the target in `RECEM_SM_ARCH`, not for the `SM_ARCH` of the Makefiles.
It defaults to `100a`, so on B300 set it to `103a` before a search. The first lines that
`campaign.sh` prints show the target it uses.

## Plan files

```
TREE      3dstar 3dbox ...       one or more directories under stencils/
DTYPE     0 1                    0 = FP32, 1 = FP64
DOMAIN    512x512x512            bench domain; NXxNY for the 2D trees
DOMAIN@2dbox 16384x16384         domain of one tree
TOPN      10                     optional: N of the final ranking
AXIS <name> <value> ...          one parameter and its values
AXIS@<tree> <name> <value> ...   values for one tree; NONE removes the parameter there
```

The axis names are the lower-case macro names without `RECEM_`, with these exceptions:
`buf` takes `rg`, `tm` or `sm`, `sched` takes the schedule name, `lead` is
`RECEM_TMA_DEPTH` and `ring_pack` is `RECEM_HALO_PACK`.

In `plans/`, the `p1_*` plans sweep the tile shape, and the `p2_*` plans sweep the remaining
parameters at the tile shapes kept from phase 1. `demo_3dstar_f64.plan` and
`smoke_engine.plan` are small plans to try the scripts.

## Output

| file | content |
|---|---|
| `cells.tsv` | the configurations of the plan |
| `legality.tsv` | stage A: one row per configuration with its class, register count and spill bytes |
| `bench.tsv` | stage B: one row per run with the domain, the GPU and the SM clock |
| `bench.top<N>.tsv` | the ranking |
| `logs/` | compiler logs of the dropped configurations |
| `machine_time.tsv` | wall-clock time of every stage |

## Other scripts

- `exact_fill.py` computes the exact-fill domain of a configuration, which holds only whole
  tiles and full waves.
- `bruteforce/rebench_xfill.sh` runs the best configurations of a finished search again, each
  on its own exact-fill domain.
- `bruteforce/probe_dies.sh` checks each GPU before a search: CUDA context, a smoke plan, and
  the SM clock under load.
