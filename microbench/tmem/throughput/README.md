# microbench/tmem/throughput

Sustained throughput of the `tcgen05` instructions against the number of warps per SM and the
number of operations in flight.

```bash
make SM_ARCH=100a NSM=152         # B200/GB200; the defaults 103a and 148 are B300

CUDA_VISIBLE_DEVICES=<g> NSM=152 ./measure_sweep_ldst.sh shard <N>    # full grid, one shard per GPU
CUDA_VISIBLE_DEVICES=<g> NSM=152 ./measure_sweep_ldst.sh cells        # selected cells
CUDA_VISIBLE_DEVICES=<g> NSM=152 ./measure_sweep_ldst.sh --num        # sweep of the transfer width
python3 analyze_ldst.py                                              # results table

[RECEM_GPU=<n>] ./measure_sweep_cp.sh                                 # tcgen05.cp
[RECEM_GPU=<n>] ./measure_sweep_shift.sh q2|q3_issue|q3_envelope      # tcgen05.shift
python3 analyze_shift.py
```

`analyze_compare_machines.py` puts the results of a second machine next to the first table.

Checks (they need `ncu`): `gate_effective_count_cp.sh` and `gate_effective_count_shift.sh`.
The ld/st sweep runs its count check for every row.
