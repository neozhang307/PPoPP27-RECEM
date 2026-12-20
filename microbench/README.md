# microbench

Latency and throughput of the on-chip memories, measured from CUDA cores.

| path | measures |
|---|---|
| `tmem/latency` | latency of `tcgen05.ld`, `tcgen05.st`, `tcgen05.cp` and `tcgen05.shift`. The same binary measures shared-memory load and warp shuffle as reference rows |
| `tmem/throughput` | sustained throughput of `tcgen05.ld`, `tcgen05.st`, `tcgen05.cp` and `tcgen05.shift` |
| `smem/throughput` | sustained shared-memory bandwidth |
| `shuffle/throughput` | warp shuffle throughput |
| `common/shape_ops.cuh` | TMEM allocation and `tcgen05.ld`/`tcgen05.st` wrappers used by the benchmarks |
| `environment_probe.cu` | prints the device properties and allocates TMEM once |

```bash
export CUDA_HOME=/path/to/cuda
make -C tmem/latency       SM_ARCH=100a            # 100a = B200/GB200, 103a = B300
make -C tmem/throughput    SM_ARCH=100a NSM=152    # NSM = number of SMs of the GPU
make -C smem/throughput    SM_ARCH=100a NSM=152
make -C shuffle/throughput SM_ARCH=100
```

The defaults are `SM_ARCH=103a` and 148 SMs, which is B300.

Every benchmark comes with two checks:

- `gate_effective_sass*` reads the SASS and checks that the timed loop holds the instructions
  the result is computed from.
- `gate_effective_count*` runs the kernel under `ncu` with two repetition counts and checks
  that the number of executed instructions grows by the expected amount.

They are needed because the compiler can remove repeated accesses to the same address. The
results stay correct, but fewer instructions run than the result assumes.

The count checks look for `ncu` in two fixed locations of the NVIDIA HPC SDK 26.3. To use
another `ncu`, set `NCU=<path to ncu>` for the `gate_effective_count*` scripts and
`NCU_BIN=<path to ncu>` for `tmem/throughput/measure_sweep_ldst.sh`, which runs its count check
for every row. `SKIP_NCU=1` makes that sweep skip the check. The README of each directory
shows the arguments of its scripts.
