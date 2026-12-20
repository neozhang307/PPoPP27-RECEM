# microbench/tmem/latency

Latency of the `tcgen05` instructions, measured with one warp.

```bash
make SM_ARCH=100a                 # B200/GB200; the default 103a is B300
R=../../../bench/results/tmem_latency
mkdir -p $R/raw/cp $R/raw/shift
./build/ldst_latency sweep $R/results.csv           # tcgen05.ld and tcgen05.st for every shape,
                                                    # plus shared-memory load and warp shuffle
./build/cp_latency sweep $R/raw/cp/results_cp.csv 16 256 16 128 2048 128    # tcgen05.cp
./build/shift_latency sweep $R/raw/shift/sweep.csv  # tcgen05.shift
./build/shift_latency env $R/raw/shift/env.csv
./build/shift_latency ff $R/raw/shift/ff.csv
./build/shift_latency map $R/raw/shift/map.csv 1 8 1 0 0 0
```

`ldst_latency` reports two latencies per shape. The issue latency is the cost of one more
operation when its result is not awaited. The sync latency is the time until the data can be
used, measured with a chain of dependent operations.

The six numbers after the output file of `cp_latency` are the LBO and SBO fields of the
shared-memory descriptor for the shapes `.4x256b`, `.128x128b` and `.128x256b`.
`./build/cp_latency verify 16 256 16 128 2048 128` checks that they copy the intended data.

`shift_latency sweep` measures the latency, the issue cost and the stream rate of
`tcgen05.shift`. `env` measures its rate for 1 to 16 warps, `ff` the issue cost from an empty
queue, and `map` where each row moves. The arguments of `map` after the output file are the
number of warpgroups, the columns per warpgroup, the number of shifts, the issuing warps
(0: warp 0 only), and the lane and the column of the shift address. The mode `count` is run by
the count check.

Checks (they need `ncu`), after the runs above:

```bash
./gate_effective_count.sh $R/raw/gate              # ldst_latency
./gate_effective_count_cp.sh $R/raw/cp/gate        # cp_latency
./gate_effective_count_shift.sh $R/raw/shift/gate  # shift_latency
python3 analyze_gate.py           # adds the check result to results.csv
python3 analyze_cp.py             # adds the cp rows and their check result to results.csv
```

Each check takes the directory it writes to and ends with a line
`== gate rows: <n>, FAIL: <m> ==`. The check of `ldst_latency` runs `ncu` 336 times and takes
close to an hour. The checks look for `ncu` in two fixed locations of the NVIDIA HPC SDK
26.3; set `NCU=<path to ncu>` to use another one.

`analyze_gate.py` and `analyze_cp.py` read the files at the paths used above. Run
`analyze_gate.py` first: it adds the `count_gate` column that `analyze_cp.py` needs.
