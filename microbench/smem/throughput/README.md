# microbench/smem/throughput

Sustained shared-memory bandwidth in bytes per cycle per SM: load, store and mixed, with
accesses of 4, 8 and 16 bytes and bank-conflict-free addressing.

```bash
make SM_ARCH=100a NSM=152                 # B200/GB200; the defaults 103a and 148 are B300
./build/smem_throughput probe             # SM count and buffer size
./build/smem_throughput verify 16 4 0 8   # result check: WB D OP NW
./measure_sweep_smem.sh                   # the sweep
python3 analyze_smem.py ../../../bench/results/smem_throughput/results_smem_b300.csv   # tables
```

`WB` is the access width in bytes (4, 8 or 16), `D` the number of operations in flight, `OP`
the direction (0 load, 1 store, 2 mixed) and `NW` the number of warps per SM.

The sweep writes `bench/results/smem_throughput/results_smem_<machine>.csv` at the top of the
repository. `<machine>` is `RECEM_MACHINE` if it is set, otherwise the model in the GPU name,
for example `b300` or `gb200`. `analyze_smem.py` takes this file as its argument. Without an
argument it reads `results_smem_gb200.csv`.

Checks:

```bash
make audit                                # SASS check
./gate_effective_count_smem.sh            # executed-count check, needs ncu
```

The count check expects 148 SMs. On a GPU with another number of SMs, set `NSM` to that
number, for example `NSM=152` on B200/GB200. The check looks for `ncu` in two fixed locations
of the NVIDIA HPC SDK 26.3; set `NCU=<path to ncu>` to use another one.

Run `analyze_smem.py` again after the count check: it then adds the result of the check to
the tables.
