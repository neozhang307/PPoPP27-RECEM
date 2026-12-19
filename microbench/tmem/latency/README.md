# microbench/tmem/latency

Latency of the `tcgen05` instructions, measured with one warp.

```bash
make SM_ARCH=100a                 # B200/GB200; the default 103a is B300
./build/ldst_latency              # tcgen05.ld and tcgen05.st for every shape,
                                  # plus shared-memory load and warp shuffle
./build/cp_latency                # tcgen05.cp
./build/shift_latency {map,sweep,env,ff,count}    # tcgen05.shift
```

`ldst_latency` reports two latencies per shape. The issue latency is the cost of one more
operation when its result is not awaited. The sync latency is the time until the data can be
used, measured with a chain of dependent operations.

Checks (they need `ncu`):

```bash
./gate_effective_count.sh         # ldst_latency
./gate_effective_count_cp.sh      # cp_latency
./gate_effective_count_shift.sh   # shift_latency
python3 analyze_gate.py           # adds the check result to results.csv
python3 analyze_cp.py             # the same for the cp rows
```
