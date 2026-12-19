# microbench/smem/throughput

Sustained shared-memory bandwidth in bytes per cycle per SM: load, store and mixed, with
accesses of 4, 8 and 16 bytes and bank-conflict-free addressing.

```bash
make SM_ARCH=100a NSM=152                 # B200/GB200; the defaults 103a and 148 are B300
./build/smem_throughput probe             # SM count and buffer size
./build/smem_throughput verify 16 4 0 8   # result check: WB D OP NW
./measure_sweep_smem.sh                   # the sweep
python3 analyze_smem.py                   # tables
```

`WB` is the access width in bytes (4, 8 or 16), `D` the number of operations in flight, `OP`
the direction (0 load, 1 store, 2 mixed) and `NW` the number of warps per SM.

Checks:

```bash
make audit                                # SASS check
./gate_effective_count_smem.sh            # executed-count check, needs ncu
```
