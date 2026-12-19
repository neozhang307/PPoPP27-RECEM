#!/bin/bash
# Timed runs of the 3D box tree: spans of at least 100 ms, 3 warm-up spans, median of 5,
# 3 passes and a fourth one in reversed order.
cd "$(dirname "$0")"
[ -z "${GATE_DEV:-}" ] || { echo "FATAL: GATE_DEV is retired - use RECEM_GPU=<n>" >&2; exit 2; }
[ -z "${TP_GPU:-}" ]   || { echo "FATAL: TP_GPU is retired - use RECEM_GPU=<n>" >&2; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${RECEM_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
case "$CUDA_VISIBLE_DEVICES" in *,*)
  echo "FATAL: CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES' names more than one device; this is a" >&2
  echo "       one-job-per-GPU workload.  Select exactly one." >&2; exit 2 ;; esac
[ -z "${RECEM_REQUIRE_GPU:-}" ] || [ "$RECEM_REQUIRE_GPU" = "$CUDA_VISIBLE_DEVICES" ] || {
  echo "FATAL: RECEM_REQUIRE_GPU=$RECEM_REQUIRE_GPU but the selected device is $CUDA_VISIBLE_DEVICES" >&2
  exit 2; }
DEV="$CUDA_VISIBLE_DEVICES"
LOCK="/dev/shm/recem_gpu${DEV}.lock"
mkdir -p logs
SESSION=${1:-default}
OUT=logs/anchor_${SESSION}.log; RAW=logs/anchor_${SESSION}_raw.log
: > "$OUT"; : > "$RAW"
echo "device CUDA_VISIBLE_DEVICES=$DEV (PCI_BUS_ID order)  lock=$LOCK" | tee -a "$OUT"
( for i in $(seq 1 3600); do nvidia-smi --query-gpu=clocks.sm --format=csv,noheader -i "$DEV"; sleep 1; done \
    > logs/clocks_${SESSION}.log ) & CLK=$!

anchor() {
  local bin=$1 T=$2 conv=$3 reps=$4 tag=$5 mode dom o rc full valid span
  if [ "$conv" = EW ]; then mode=ewanchor; dom="0 0 0"; else mode=anchor; dom="512 512 512"; fi
  for try in 1 2 3; do
    o=$(flock -x "$LOCK" ./build/$bin $dom $mode $reps $T 0 config 2>&1); rc=$?
    [ $rc -ne 4 ] && break; reps=$((reps*2))
  done
  full=$(echo "$o" | grep -oE "full-domain  GCells.step/s: [0-9.]+" | grep -oE "[0-9.]+$")
  valid=$(echo "$o" | grep -oE "valid-region GCells.step/s .[0-9x]+.: [0-9.]+" | grep -oE "[0-9.]+$")
  span=$(echo "$o" | grep -oE "median_span=[0-9.]+" | cut -d= -f2)
  printf "%-24s %-3s %-4s reps=%-5s span=%-8s full=%-8s valid=%-8s %s\n" \
    "$bin" "T$T" "$conv" "$reps" "$span" "$full" "$valid" "$tag" | tee -a "$OUT"
  echo "$o" >> "$RAW"
}

matrix() { local conv=$1 reps=$2
  anchor p4_t2_n8_rg_ser   2 "$conv" "$reps" "o4 REG  n8   ZSEG123"
  anchor p4_t2_n12_rg_ser  2 "$conv" "$reps" "o4 REG  n12  ZSEG123"
  anchor p4_t2_n16_rg_ser  2 "$conv" "$reps" "o4 REG  n16  ZSEG123  <- EW baseline cell"
  anchor p4_t2_n8_tm_ser   2 "$conv" "$reps" "o4 TMEM n8   ZSEG123"
  anchor p4_t2_n12_tm_ser  2 "$conv" "$reps" "o4 TMEM n12  ZSEG123"
  anchor p4_t2_n16_tm_ser  2 "$conv" "$reps" "o4 TMEM n16  ZSEG123"
}
control() { local conv=$1 reps=$2
  anchor s_t2_n8_rg_ser    2 "$conv" "$reps" "o0 REG  n8   CONTROL (recorded EW 539.5 / std 461.0)"
  anchor s_t2_n12_rg_ser   2 "$conv" "$reps" "o0 REG  n12  CONTROL (recorded EW 533.1 / std 477.0)"
  anchor s_t2_n16_rg_ser   2 "$conv" "$reps" "o0 REG  n16  CONTROL (recorded EW 554.2 / std 383.9)"
  anchor s_t2_n8_tm_ser    2 "$conv" "$reps" "o0 TMEM n8   CONTROL"
  anchor s_t2_n12_tm_ser   2 "$conv" "$reps" "o0 TMEM n12  CONTROL"
  anchor s_t2_n16_tm_ser   2 "$conv" "$reps" "o0 TMEM n16  CONTROL"
}
champs() { local conv=$1 reps=$2
  anchor p4z226_t2_n8_rg_ser  2 "$conv" "$reps" "ZSEG226 n8  <- best on EW"
  anchor p4z100_t2_n8_rg_ser  2 "$conv" "$reps" "ZSEG100 n8  <- best on std512"
  anchor p4z154_t2_n8_rg_ser  2 "$conv" "$reps" "ZSEG154 n8  (EW alternative)"
  anchor p4z125_t2_n12_rg_ser 2 "$conv" "$reps" "ZSEG125 n12 <- std baseline cell"
  anchor p4z096_t2_n16_rg_ser 2 "$conv" "$reps" "ZSEG096 n16"
}

for pass in 1 2 3; do
  echo "--- pass $pass (${SESSION}) : std512 convention, valid 508^3 ---" | tee -a "$OUT"
  champs  STD 400; matrix STD 400; control STD 400
  echo "--- pass $pass (${SESSION}) : EW convention, domain 480x1036x492, valid 476x1032x488 ---" | tee -a "$OUT"
  champs  EW  200; matrix EW  200; control EW  200
done

echo "--- pass 4: EW headline block, REVERSED order (order-artifact control) ---" | tee -a "$OUT"
anchor s_t2_n16_rg_ser     2 EW 200 "REV o0 REG n16 CONTROL"
anchor p4_t2_n16_tm_ser    2 EW 200 "REV o4 TMEM n16"
anchor p4_t2_n16_rg_ser    2 EW 200 "REV o4 REG  n16"
anchor p4z100_t2_n8_rg_ser 2 EW 200 "REV best-std on EW"
anchor p4z226_t2_n8_rg_ser 2 EW 200 "REV best-EW, measured last"

kill $CLK 2>/dev/null
echo "--- SM clock histogram (device $DEV, free run, whole ${SESSION} pass) ---" | tee -a "$OUT"
sort logs/clocks_${SESSION}.log | uniq -c | sort -rn | head -5 | tee -a "$OUT"
