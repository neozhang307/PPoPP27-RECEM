# configs

`paper_configs.tsv` lists the 80 RECEM configurations of the comparison figures in the paper.
Each row has the complete `-DRECEM_*` flag vector, the domain and the measured rate.

| set | machine | precision | rows | paper |
|---|---|---|---:|---|
| `common-domain` | GB200 | FP32, FP64 | 16 + 16 | Fig. 7 |
| `common-domain` | B300 | FP32 | 16 | Fig. 11 (appendix of the arXiv version) |
| `exact-fill` | GB200 | FP32, FP64 | 16 + 16 | Fig. 9 (3D star r4) and Fig. 10 (appendix of the arXiv version) |

Every group of 16 holds one REG and one TMEM configuration for each of the eight workloads:
3D star r1 to r4, 3D box r1, Poisson, 2D star r1 and 2D box r1.

The FP32 configurations were found by search on B300 and run unchanged on GB200, so the two
FP32 `common-domain` groups hold the same sixteen configurations. The FP64 configurations were
found by search on GB200. The `exact-fill` configuration of a workload can differ from its
`common-domain` one: each set keeps the configuration that is fastest on its own domains.

## Columns

| column | meaning |
|---|---|
| `set` | `common-domain`: 512^3 in 3D and 16384^2 in 2D, the domains shared with the baselines. `exact-fill`: the configuration's own domain, which holds only whole tiles and full waves |
| `figure` | the figure of the paper that shows the row |
| `machine`, `sm_arch` | `gb200` builds for `sm_100a`, `b300` for `sm_103a` |
| `precision`, `workload`, `tree` | `tree` is the directory under `stencils/` |
| `backend` | `REG` or `TMEM`, that is `RECEM_BUF` 2 or 0 |
| `T`, `nwarp` | temporal depth and warps per CTA |
| `domain` | the extents passed on the command line |
| `gstencil_per_s` | the measured rate, the median over the repeats of the configuration |
| `reps`, `cset` | `exact-fill` rows: repetition count and coefficient set of the timed run |
| `cfgtag` | name of the configuration; its last field is a digest of the configuration |
| `flags` | the complete flag vector |

## Build and run one configuration

`commands.sh` prints the commands of a row. It compiles and runs nothing.

```bash
export CUDA_HOME=/path/to/cuda
./configs/commands.sh 3dstar_f32_r1_T6_n12_tm_SER_a15b8184 common-domain gb200
./configs/commands.sh 3dstar_f32_r4_T2_n12_tm_SER_3e771e2e exact-fill
```

The two sets are measured by two harnesses. In both, the rate counts the stencil updates of
the valid region only.

- `common-domain` uses `stencils/compare`. It credits exactly the common domain, takes 15
  samples of at least 0.1 s after at least 1 s of warm-up, and reports the median. It runs the
  correctness check of the tree first and measures only if the check passes.
- `exact-fill` uses the harness of the tree in `anchor` mode on the configuration's own domain.
  Run `check` first. The count in `reps` is a starting value: raise it until every timed span
  is at least 100 ms.

## Reading the rates

The rates are the values plotted in the paper. A new run does not reproduce them to the digit.
The GB200 measurements are three repeats on one GPU, which agreed within 0.13 %; another GPU,
clock or driver changes the number.

The four 2D star `exact-fill` rows come from runs whose timed spans were slightly under 100 ms.
Their correctness check passed. They are listed because the workload has no other exact-fill
measurement.
