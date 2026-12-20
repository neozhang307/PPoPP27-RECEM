# microbench/tmem/throughput

Sustained throughput of the `tcgen05` instructions against the number of warps per SM and the
number of operations in flight.

```bash
make SM_ARCH=100a NSM=152         # B200/GB200; the defaults 103a and 148 are B300

CUDA_VISIBLE_DEVICES=<g> NSM=152 ./measure_sweep_ldst.sh shard <N>    # full grid, one shard per GPU
CUDA_VISIBLE_DEVICES=<g> NSM=152 ./measure_sweep_ldst.sh cells        # selected cells
CUDA_VISIBLE_DEVICES=<g> NSM=152 ./measure_sweep_ldst.sh --num        # sweep of the transfer width
python3 analyze_ldst.py                                              # results table
```

`analyze_compare_machines.py` puts the results of a second machine next to the first table.

The ld/st sweep runs its count check under `ncu` for every row. It looks for `ncu` in two
fixed locations of the NVIDIA HPC SDK 26.3; set `NCU_BIN=<path to ncu>` to use another one,
or `SKIP_NCU=1` to skip the check.

The scripts below run on device 0 unless `RECEM_GPU=<n>` or `CUDA_VISIBLE_DEVICES=<n>`
selects another. Their count checks need `ncu` and look for it in the same two locations; set
`NCU=<path to ncu>` to use another one.

`tcgen05.cp`. The count check takes the directory it writes to. It expects 148 SMs (B300):
`make NSM=<n>` builds `cp_throughput` for another number of SMs, but the check keeps 148.

```bash
./gate_effective_count_cp.sh ../../../bench/results/tmem_cp/gate    # count check
./measure_sweep_cp.sh                                               # sweep
```

`tcgen05.shift`. `gate_effective_count_shift.sh` takes the name of a group of runs: `q1`,
`q1_issue`, `q1_bytes`, `q2`, `q3_issue` or `q3_envelope`. `measure_sweep_shift.sh` times the
groups `q2`, `q3_issue` and `q3_envelope`. Each of them runs only after the count check of the
same name has passed; otherwise it stops with exit status 1 and prints nothing. The `q1`
groups check what the instruction does, not its speed. `q1_bytes` is a diagnostic that
`analyze_shift.py` does not read. Run in this order:

```bash
./gate_effective_count_shift.sh q1
./gate_effective_count_shift.sh q1_issue
./gate_effective_count_shift.sh q2
./measure_sweep_shift.sh q2
./gate_effective_count_shift.sh q3_issue
./measure_sweep_shift.sh q3_issue
./gate_effective_count_shift.sh q3_envelope
./measure_sweep_shift.sh q3_envelope
Q=../../../bench/results/tmem_shift/raw/q1
mkdir -p $Q
./build/shift_throughput q1 0 0 0 $Q/q0_c0_k0.csv
./build/shift_throughput q1 0 0 1 $Q/q0_c0_k1.csv
./build/shift_throughput q1 0 0 2 $Q/q0_c0_k2.csv
./build/shift_throughput q1 0 0 32 $Q/q0_c0_k32.csv
./build/shift_throughput q1 0 8 1 $Q/q0_c8_k1.csv
./build/shift_throughput q1 32 8 1 $Q/q1_c8_k1.csv
./build/shift_throughput q1 96 504 1 $Q/q3_c504_k1.csv
gzip -f $Q/*.csv
./build/shift_throughput completion 0 512 > $Q/completion_motion_v0.log
./build/shift_throughput q1 0 1 1 $Q/col1.csv > $Q/alignment_col1.log 2>&1
./build/shift_throughput q1 1 0 1 $Q/lane1.csv > $Q/alignment_lane1.log 2>&1
python3 analyze_shift.py
```

The lines from `Q=` on write the inputs of the `q1` part of `analyze_shift.py`: the full
readback tables of seven shift cases (`q1 <lane> <column> <shifts> <file>`), a completion
test, and two shifts at a misaligned address, which must fail with `misaligned address`; these
two commands end with a non-zero exit status.
`analyze_shift.py` also reads the ptxas log and the SASS of `shift_throughput`. `make` writes
them to `bench/results/tmem_shift/raw/build` when it builds that binary; run `make -B shift` if
they are missing. `python3 analyze_shift.py q2` (or `q3`) analyzes one group alone. The
`q3_envelope` check and its analysis also expect 148 SMs. The results are appended to
`bench/results/tmem_shift/results.csv`.
