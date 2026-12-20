# microbench/shuffle/throughput

Warp shuffle throughput in shuffles per cycle per SM, for 1, 2, 4 and 8 warps per SM and
1, 2, 4, 8, 16 and 32 independent chains per thread.

```bash
make SM_ARCH=100                      # B200/GB200; the default 103 is B300
./build/shfl
make audit                            # SASS check
./gate_effective_count.sh [outdir]    # executed-count check, needs ncu
```

The count check looks for `ncu` in two fixed locations of the NVIDIA HPC SDK 26.3; set
`NCU=<path to ncu>` to use another one.

The shuffle latency is measured by `../../tmem/latency`.
