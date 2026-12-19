#!/bin/bash
# Sweep driver for measure_ldst_throughput.
set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${RECEM_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
case "$CUDA_VISIBLE_DEVICES" in
  ''|*[!0-9]*) echo "REFUSING: device '$CUDA_VISIBLE_DEVICES' is not a single non-negative integer" >&2; exit 2 ;;
esac
if [ -n "${RECEM_REQUIRE_GPU:-}" ] && [ "$RECEM_REQUIRE_GPU" != "$CUDA_VISIBLE_DEVICES" ]; then
  echo "REFUSING: RECEM_REQUIRE_GPU=$RECEM_REQUIRE_GPU but the selected device is $CUDA_VISIBLE_DEVICES" >&2
  exit 2
fi
DEV="$CUDA_VISIBLE_DEVICES"
HERE="$(cd "$(dirname "$0")" && pwd)"
BIN="$HERE/build/ldst_throughput"
NCU="${NCU_BIN:-}"
if [ -z "$NCU" ]; then
  for c in /opt/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin/ncu \
           /shared/software/hpc_sdk/Linux_aarch64/26.3/compilers/bin/ncu; do
    [ -x "$c" ] && { NCU="$c"; break; }
  done
fi
NSM="${NSM:-148}"
OUT="$HERE/../../../bench/results/tmem_throughput"
RAW="${RAW_OVERRIDE:-$OUT/raw/v2/v3}"
SHA="$(cd "$HERE" && git rev-parse --short HEAD 2>/dev/null || echo unknown)"
GPU="$DEV"
NCU_ITERS=100
mkdir -p "$RAW/counts" "$RAW/rates" "$RAW/clocks"
HDR="sha,gpu,kind,family,cfg,d,op,place,nsel,launch,regs,iters,reps,env_med_Bcy_SM,env_min_Bcy_SM,env_max_Bcy_SM,perwarp_mean_Bcy,perwarp_x_nsel_Bcy,env_cy_med,wall_ms,gbs_wall,gbs_at_clk,implied_mhz,clock_mhz,bytes_per_op,outstanding_B,cv_pct,covered,sterr,gate_verdict,gate_body_unit"

CSV=""; KIND=""; VOIDKIND="v3void"; SLOTGATE=0; VERB=v3; LOG="$RAW/sweep_ldst.log"
fam(){ local n=("32x32b.x16" "32x32b.x32" "16x64b.x16" "16x128b.x8" "16x256b.x4" "16x32bx2.x16" \
                "32x32b.x1" "32x32b.x2" "32x32b.x4" "32x32b.x8" "16x64b.x8" "16x32bx2.x32" \
                "16x32bx2.x8" "16x32bx2.x4" "16x64b.x4" \
                "16x64b.x1" "16x64b.x2" "16x128b.x1" "16x128b.x2" "16x256b.x1" "16x256b.x2" \
                "16x32bx2.x1" "16x32bx2.x2"); echo "${n[$1]}"; }
nreg_of(){ local v=(16 32 16 16 16 16 1 2 4 8 8 32 8 4 4 1 2 2 4 4 8 1 2); echo "${v[$1]}"; }
opcols_of(){ local v=(16 32 32 32 32 16 1 2 4 8 16 32 8 4 8 2 4 4 8 8 16 1 2); echo "${v[$1]}"; }
rowsplit_of(){ local v=(0 0 1 1 1 1 0 0 0 0 1 1 1 1 1 1 1 1 1 1 1 1 1); echo "${v[$1]}"; }
off_of(){ case "$1" in 5|11|12|13|21|22) echo 128;; *) echo 0;; esac; }
launch_of(){ local place=$1 n=$2; if [ "$place" -eq 0 ]; then echo $((4*(n-1)+1)); else echo "$n"; fi; }
row_done(){ awk -F, -v k=$KIND -v v=$VOIDKIND -v c=$1 -v d=$2 -v o=$3 -v p=$4 -v n=$5 \
  '($3==k||$3==v)&&$5==c&&$6==d&&$7==o&&$8==p&&$9==n{f=1} END{exit f?0:1}' "$CSV" 2>/dev/null; }
ncu_count(){ echo "$1" | awk -F'","' -v m="$2" '$0 ~ m {gsub(/[",]/,"",$NF); print $NF}' | tail -1; }

do_cell(){
  local cfg=$1 d=$2 op=$3 place=$4 nsel=$5 kind="${6:-$KIND}"
  local launch; launch=$(launch_of "$place" "$nsel")
  KIND="$kind"; if row_done "$cfg" "$d" "$op" "$place" "$nsel"; then return; fi

  if [ "$SLOTGATE" = 1 ] && [ "$op" -eq 1 ] && [ "$place" -eq 1 ]; then
    local opc rs off maxslot own span foot stp reach twin slotskip
    opc=$(opcols_of "$cfg"); rs=$(rowsplit_of "$cfg"); off=$(off_of "$cfg")
    maxslot=$(( (nsel-1) >> 2 ))
    if [ "$rs" -eq 1 ]; then
      if [ "$maxslot" -ge 2 ]; then own=256; else own=512; fi
      if [ "$off" -ne 0 ] && [ "$maxslot" -ge 2 ]; then span=$off; else span=256; fi
    else
      if [ "$maxslot" -ge 1 ]; then own=128; else own=512; fi
      span=128
    fi
    foot=$(( d*opc )); stp=$(( span/foot )); [ "$stp" -lt 1 ] && stp=1
    reach=$(( stp*foot ))
    if [ "$off" -ne 0 ] && [ "$span" -gt "$off" ]; then twin=$(( 2*off )); else twin=$off; fi
    slotskip=0
    [ $(( reach+off )) -gt "$own" ] && slotskip=1
    [ "$off" -ne 0 ] && [ "$reach" -gt "$twin" ] && slotskip=1
    if [ "$slotskip" = 1 ]; then
      echo "$SHA,$GPU,$VOIDKIND,$(fam $cfg),$cfg,$d,$op,$place,$nsel,$launch,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,st-spread-slot-overflow-skip,-" >> "$CSV"; sync
      echo "SKIP-st-slot c$cfg d$d spread$nsel (reach=$reach off=$off own=$own twin=$twin)" >>"$LOG"; return; fi
  fi

  local vout vrc; vout=$("$BIN" "verify$VERB" "$cfg" "$d" "$op" "$place" "$nsel" "$launch" 2>&1); vrc=$?
  printf '%s\n' "$vout" >>"$LOG"
  if echo "$vout" | grep -q ABSENT; then
    local acct; acct=$(echo "$vout" | sed -n 's/^VERIFY,ABSENT,//p'); [ -n "$acct" ] || acct=register-capacity
    echo "$SHA,$GPU,$VOIDKIND,$(fam $cfg),$cfg,$d,$op,$place,$nsel,$launch,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,$acct,-" >> "$CSV"; sync
    echo "VOID($acct) c$cfg d$d o$op p$place n$nsel" >>"$LOG"; return; fi
  if echo "$vout" | grep -q FAIL; then echo "VERIFY-FAIL c$cfg d$d o$op p$place n$nsel :: $vout" >>"$LOG"; return; fi
  if [ "$vrc" -ne 0 ] || ! echo "$vout" | grep -q '^VERIFY,'; then
    echo "$SHA,$GPU,$VOIDKIND,$(fam $cfg),$cfg,$d,$op,$place,$nsel,$launch,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,verify-fault,-" >> "$CSV"; sync
    echo "VOID(verify-fault) c$cfg d$d o$op p$place n$nsel rc=$vrc" >>"$LOG"; return; fi

  local i1=$NCU_ITERS i2=$((2*NCU_ITERS))
  local metric="smsp__sass_inst_executed_op_tmem_ldt.sum,smsp__sass_inst_executed_op_tmem_stt.sum"
  local gm; if [ "$op" -eq 0 ]; then gm="tmem_ldt"; else gm="tmem_stt"; fi
  local sf=1; case "$cfg" in 5|11|12|13|21|22) sf=2;; esac
  local body=$(( NSM*nsel*NCU_ITERS*d*sf ))
  local gverdict="PASS"
  if [ "${SKIP_NCU:-0}" = 1 ]; then
    gverdict="ncu-LaunchFail-16x32bx2;rotverify+SASS-static"
  else
  local clog="$RAW/counts/g${GPU}_c${cfg}_d${d}_o${op}_p${place}_n${nsel}.log"; : > "$clog"
  local gate=PASS deltas=()
  for tr in 1 2 3; do
    local o1 o2 c1 c2
    o1=$("$NCU" --csv --metrics "$metric" "$BIN" "ncu_one$VERB" "$cfg" "$d" "$op" "$place" "$nsel" "$launch" "$i1" 2>>"$clog")
    o2=$("$NCU" --csv --metrics "$metric" "$BIN" "ncu_one$VERB" "$cfg" "$d" "$op" "$place" "$nsel" "$launch" "$i2" 2>>"$clog")
    echo "$o1" >>"$clog"; echo "$o2" >>"$clog"
    c1=$(ncu_count "$o1" "$gm"); c2=$(ncu_count "$o2" "$gm")
    if ! [[ "$c1" =~ ^[0-9]+$ && "$c2" =~ ^[0-9]+$ ]]; then gate=FAIL; deltas+=("NA"); continue; fi
    deltas+=($((c2-c1))); [ $((c2-c1)) -ne "$body" ] && gate=FAIL
  done
  echo "COUNTGATE g$GPU c$cfg d$d o$op p$place n$nsel gate($gm): deltas=${deltas[*]} expect=$body -> $gate" >>"$LOG"
  [ "$gate" != PASS ] && { echo "$SHA,$GPU,$VOIDKIND,$(fam $cfg),$cfg,$d,$op,$place,$nsel,$launch,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,count-gate-FAIL,$body" >> "$CSV"; sync; return; }
  fi

  local clkcsv="$RAW/clocks/g${GPU}_c${cfg}_d${d}_o${op}_p${place}_n${nsel}.clocks.csv"
  nvidia-smi --query-gpu=timestamp,clocks.sm --format=csv,noheader,nounits -lms 200 -i "$GPU" > "$clkcsv" 2>/dev/null & local kp=$!
  local cal rec; cal=$("$BIN" "calibrate$VERB" "$cfg" "$d" "$op" "$place" "$nsel" "$launch" 3000 2>&1)
  printf '%s\n' "$cal" >>"$LOG"
  rec=$(echo "$cal"|sed -n 's/.*rec=\([0-9]*\).*/\1/p')
  if ! echo "$cal" | grep -q '^CAL,' || [ -z "$rec" ]; then
    kill "$kp" 2>/dev/null
    echo "$SHA,$GPU,$VOIDKIND,$(fam $cfg),$cfg,$d,$op,$place,$nsel,$launch,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,calibrate-fault,-" >> "$CSV"; sync
    echo "VOID(calibrate-fault) c$cfg d$d o$op p$place n$nsel" >>"$LOG"; return; fi
  [ "$rec" -lt 4000 ] && rec=4000; [ "$rec" -gt 4000000 ] && rec=4000000
  local line; line=$("$BIN" "run$VERB" "$cfg" "$d" "$op" "$place" "$nsel" "$launch" "$rec" 5 0 2>&1)
  kill "$kp" 2>/dev/null
  printf '%s\n' "$line" >> "$RAW/rates/g${GPU}_c${cfg}_d${d}_o${op}_p${place}_n${nsel}.log"
  if ! echo "$line" | grep -q '^RUN,'; then
    printf '%s\n' "$line" >>"$LOG"
    echo "$SHA,$GPU,$VOIDKIND,$(fam $cfg),$cfg,$d,$op,$place,$nsel,$launch,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,-,run-fault,-" >> "$CSV"; sync
    echo "VOID(run-fault) c$cfg d$d o$op p$place n$nsel" >>"$LOG"; return; fi
  line=$(printf '%s\n' "$line" | grep '^RUN,' | tail -1)
  IFS=, read -r _t f cf dd oo pp nn ll rg it rp em emn emx pwm pwx ecy wl gw _gc im _ck bpo ost cv cov st <<<"$line"
  local clk; clk=$(awk -F, 'NR>0{gsub(/ /,"",$2); if($2+0>m)m=$2+0} END{print (m>0?m:0)}' "$clkcsv" 2>/dev/null)
  { [ -z "$clk" ] || [ "$clk" = 0 ]; } && clk=$(printf '%.0f' "$im")
  local gc; gc=$(awk -v e="$em" -v c="$clk" -v s="$NSM" 'BEGIN{printf "%.3f", e*s*c/1000}')
  echo "$SHA,$GPU,$kind,$f,$cf,$dd,$oo,$pp,$nn,$ll,$rg,$it,$rp,$em,$emn,$emx,$pwm,$pwx,$ecy,$wl,$gw,$gc,$im,$clk,$bpo,$ost,$cv,$cov,$st,$gverdict,$body" >> "$CSV"
  sync
  echo "DONE g$GPU $kind c$cfg d$d o$op p$place n$nsel env=$em pw=$pwm regs=$rg clk=$clk" >>"$LOG"
}

calib(){
  do_cell 1 4 0 1 8  v3calib
  do_cell 3 4 1 1 16 v3calib
}

grid_cfgop(){ local cfg=$1 op=$2 d n
  for d in 1 2 4 6 8; do
    for n in $SWEEP_STACK;  do do_cell "$cfg" "$d" "$op" 0 "$n" v3grid; done
    for n in $SWEEP_SPREAD; do do_cell "$cfg" "$d" "$op" 1 "$n" v3grid; done
  done
  if [ "$cfg" -eq 1 ] && [ "$op" -eq 0 ]; then
    for n in 6 10 12; do for d in 1 2 4 6; do do_cell 1 "$d" 0 1 "$n" v3grid; done; done
    for d in 3 5;      do do_cell 1 "$d" 0 1 8 v3grid; done
  fi
}

SWEEP_CFGS="${SWEEP_CFGS:-0 1 2 3 4 5}"
SHARDS="${SHARDS:-4}"

SWEEP_STACK="${SWEEP_STACK:-1 2 3 4}"
SWEEP_SPREAD="${SWEEP_SPREAD:-4 8 16}"

shard(){ local N=$1
  case "$SHARDS" in ''|*[!0-9]*|0) echo "SHARDS must be a positive integer" >&2; exit 2;; esac
  if [ "$N" -ge "$SHARDS" ]; then
    echo "shard $N does not exist: SHARDS=$SHARDS numbers them 0..$((SHARDS-1))" >&2; exit 2
  fi
  CSV="${CSV_OVERRIDE:-$OUT/results_v3_gpu${GPU}.csv}"; [ -f "$CSV" ] || echo "$HDR" > "$CSV"
  LOG="$RAW/sweep_ldst_gpu${GPU}.log"
  echo "SHARD $N/$SHARDS on GPU $GPU cfgs=[$SWEEP_CFGS] start $(date)" >>"$LOG"
  calib
  local cfg op i=0
  for cfg in $SWEEP_CFGS; do for op in 0 1; do
    [ $(( i % SHARDS )) -eq "$N" ] && grid_cfgop "$cfg" "$op"
    i=$((i+1))
  done; done
  echo "SHARD $N GPU $GPU COMPLETE $(date): grid=$(grep -c ',v3grid,' "$CSV") calib=$(grep -c ',v3calib,' "$CSV") voids=$(grep -c ',v3void,' "$CSV")" | tee -a "$LOG"
}

NUM_CFGS="${NUM_CFGS:-6 7 8 9 0 1 2 3 4 5 10 11 12 13 14 15 16 17 18 19 20 21 22}"
NUM_DEPTHS="${NUM_DEPTHS:-1 2 4 6 8 12 16 24 32 48 64 96 128 192}"
num_preset(){ local which="${1:-spread}" cfg d
  case "$which" in spread|warp|all) ;; *) echo "usage: --num [spread|warp|all]"; exit 2;; esac
  RAW="${RAW_OVERRIDE:-$OUT/raw/num}"; mkdir -p "$RAW/counts" "$RAW/rates" "$RAW/clocks"
  LOG="$RAW/sweep_num.log"
  CSV="${CSV_OVERRIDE:-$OUT/results_num_raw.csv}"; [ -f "$CSV" ] || echo "$HDR" > "$CSV"
  KIND=num; VOIDKIND=numvoid; VERB=num; SLOTGATE=1
  echo "NUM preset ($which) start $(date) on GPU $GPU sha $SHA NSM=$NSM" >>"$LOG"
  for cfg in $NUM_CFGS; do
    for d in $NUM_DEPTHS; do
      if [ "$which" != warp ]; then
        do_cell "$cfg" "$d" 0 1 8 num
        do_cell "$cfg" "$d" 1 1 8 num
        do_cell "$cfg" "$d" 0 1 4  num
        do_cell "$cfg" "$d" 1 1 4  num
        do_cell "$cfg" "$d" 0 1 16 num
        do_cell "$cfg" "$d" 1 1 16 num
      fi
      if [ "$which" != spread ]; then
        do_cell "$cfg" "$d" 0 0 1 num
        do_cell "$cfg" "$d" 1 0 1 num
      fi
    done
  done
  echo "NUM preset ($which) COMPLETE $(date): rows=$(grep -c ',num,' "$CSV") void=$(grep -c ',numvoid,' "$CSV")" | tee -a "$LOG"
}

MODE="${1:-anchor}"
case "$MODE" in
  --num|num) num_preset "${2:-spread}" ;;
  anchor) CSV="$OUT/results_v2.csv"; KIND=v3cell
    do_cell 1 4 0 0 1; do_cell 1 1 0 0 1; do_cell 1 2 0 0 1; do_cell 1 6 0 0 1; do_cell 1 8 0 0 1 ;;
  cells)  CSV="$OUT/results_v2.csv"; KIND=v3cell
    do_cell 1 2 0 1 16; do_cell 0 4 0 1 16; do_cell 2 1 0 1 16
    do_cell 1 4 0 1 8;  do_cell 1 2 0 0 4;  do_cell 3 4 1 1 16
    echo "SWEEP_V3 cells COMPLETE: v3cell rows=$(grep -c ',v3cell,' "$CSV")" ;;
  calib)  CSV="${CSV_OVERRIDE:-$OUT/results_v3_gpu${GPU}.csv}"; [ -f "$CSV" ] || echo "$HDR" > "$CSV"; calib ;;
  shard)  shard "${2:?shard N required}" ;;
  *) echo "unknown mode $MODE (anchor|cells|calib|shard N|--num [spread|warp|all])"; exit 2 ;;
esac
