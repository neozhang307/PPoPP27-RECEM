# Builds the 3D box stencil (radius 1 or 2) kernel:
# test configurations, refused configurations and SASS listings.
# SM_ARCH=100a (GB200) or 103a (B300).
CUDA_HOME ?= $(firstword $(wildcard /shared/software/hpc_sdk/Linux_$(shell uname -m)/26.3/cuda) \
                         $(wildcard /opt/nvidia/hpc_sdk/Linux_$(shell uname -m)/26.3/cuda))
NVCC      := $(CUDA_HOME)/bin/nvcc
CUOBJDUMP := $(CUDA_HOME)/bin/cuobjdump
BUILD     := build
COMMON := -O3 -std=c++17 -Xptxas -v -lineinfo --expt-relaxed-constexpr -Xcompiler -fopenmp
SM_ARCH ?= 100a
ARCH_A := -gencode arch=compute_$(SM_ARCH),code=sm_$(SM_ARCH)
LIBS   := -lcuda -lgomp
SRC    := main.cu kernel.cuh Makefile

define RECEM_RULE
$(BUILD)/$(1): $(SRC)
	@mkdir -p $(BUILD)
	$(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o $$@ $(LIBS) 2> $(BUILD)/ptxas_$(1).log
	@printf "%-34s " "$(1)"; grep -E "Used [0-9]+ registers" $(BUILD)/ptxas_$(1).log | tail -1 | tr '\n' ' '; echo
	@if grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' $(BUILD)/ptxas_$(1).log; then \
	   b=$$$$(grep -oE '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' $(BUILD)/ptxas_$(1).log | tr '\n' ' '); \
	   printf "*** SPILL: %s %s-- RECORDED, NOT QUOTABLE (the audit and the campaign engine refuse it; the build does not)\n" "$(1)" "$$$$b"; fi
ALL += $(BUILD)/$(1)
endef
define RECEM_VOIDR
$(BUILD)/voidr_$(1).log: $(SRC)
	@mkdir -p $(BUILD)
	-@$(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o /dev/null $(LIBS) > $$@ 2>&1; \
	  printf "%-30s " "VOID-R $(1)"; \
	  m=$$$$(grep -oE 'Used [0-9]+ registers[^\n]*' $$@ | tail -1); \
	  if [ -z "$$$$m" ]; then m="*** (NO PTXAS LINE: this VOID-R probe reported no register count)"; fi; \
	  echo "$$$$m"
VOIDS += $(BUILD)/voidr_$(1).log
endef
define RECEM_VOID
$(BUILD)/void_$(1).log: $(SRC)
	@mkdir -p $(BUILD)
	-@$(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o /dev/null $(LIBS) > $$@ 2>&1; \
	  printf "%-30s " "VOID-A $(1)"; \
	  m=$$$$(tr '\n' ' ' < $$@ | grep -oE 'static assertion failed with "[^"]*"' | head -1); \
	  if [ -z "$$$$m" ]; then m=$$$$(grep -oE '#error[^\n]*' $$@ | head -1); fi; \
	  if [ -z "$$$$m" ]; then m="*** (compiled OK - NOT A VOID CELL: the refusal this probe asserts does not exist)"; fi; \
	  echo "$$$$m" | cut -c1-150
VOIDS += $(BUILD)/void_$(1).log
endef

F32:=-DRECEM_F64=0
F64:=-DRECEM_F64=1
STK0 := -DRECEM_MBAR_INIT_WARPS=0 -DRECEM_SKIP_PROLOGUE_WAITS=0 -DRECEM_GUARD_RING=0
G1 :=-DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=4 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4
G1W:=-DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=4 -DRECEM_RTZ=5 -DRECEM_TMA_DEPTH=5
R2M:=-DRECEM_RAD=2 -DRECEM_RTX=1 -DRECEM_RTY=2 -DRECEM_RTZ=6 -DRECEM_TMA_DEPTH=6 -DRECEM_NWARP=8
N4 :=-DRECEM_NWARP=4
N8 :=-DRECEM_NWARP=8
RG :=-DRECEM_BUF=2
SM :=-DRECEM_BUF=1
TM :=-DRECEM_BUF=0
SER:=-DRECEM_SCHED=0
BAT:=-DRECEM_SCHED=1
O0 :=-DRECEM_OPFORM=0
O4 :=-DRECEM_OPFORM=4
M0 :=-DRECEM_PIPELINE_UNROLL=1

$(eval $(call RECEM_RULE,s_t2_n4_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t2_n4_sm_ser,$(F32) $(G1) -DRECEM_T=2 $(N4) $(SM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t2_n4_tm_ser,$(F32) $(G1) -DRECEM_T=2 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t2_n4_rg_bat,$(F32) $(G1) -DRECEM_T=2 $(N4) $(RG) $(BAT) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t2_n4_sm_bat,$(F32) $(G1) -DRECEM_T=2 $(N4) $(SM) $(BAT) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t2_n4_tm_bat,$(F32) $(G1) -DRECEM_T=2 $(N4) $(TM) $(BAT) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t2_n4_rg_ser_M0,$(F32) $(G1) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) $(M0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t2_n8_sm_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t2_n8_tm_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t5_n4_rg_ser,$(F32) $(G1) -DRECEM_T=5 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t5_n4_tm_ser,$(F32) $(G1) -DRECEM_T=5 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t8_n8_rg_ser,$(F32) $(G1) -DRECEM_T=8 $(N8) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t8_n8_tm_ser,$(F32) $(G1) -DRECEM_T=8 $(N8) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_f64_t2_n4_rg_ser,$(F64) $(G1) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_f64_t2_n4_sm_ser,$(F64) $(G1) -DRECEM_T=2 $(N4) $(SM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_f64_t2_n4_tm_ser,$(F64) $(G1) -DRECEM_T=2 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_r2_t2_n8_rg_ser,$(F32) $(R2M) -DRECEM_T=2 $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_r2_t2_n8_sm_ser,$(F32) $(R2M) -DRECEM_T=2 $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_r2_t2_n8_tm_ser,$(F32) $(R2M) -DRECEM_T=2 $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,s_t5_n4_sm_ser,$(F32) $(G1) -DRECEM_T=5 $(N4) $(SM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t5_n4_rg_bat,$(F32) $(G1) -DRECEM_T=5 $(N4) $(RG) $(BAT) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t5_n4_sm_bat,$(F32) $(G1) -DRECEM_T=5 $(N4) $(SM) $(BAT) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t5_n4_tm_bat,$(F32) $(G1) -DRECEM_T=5 $(N4) $(TM) $(BAT) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t8_n8_rg_bat,$(F32) $(G1) -DRECEM_T=8 $(N8) $(RG) $(BAT) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t8_n8_tm_bat,$(F32) $(G1) -DRECEM_T=8 $(N8) $(TM) $(BAT) $(O0) -DRECEM_MINCTA=1))
G1X1 := -DRECEM_RAD=1 -DRECEM_RTX=1 -DRECEM_RTY=4 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4
$(eval $(call RECEM_RULE,s_t8_n8_sm_ser_x1,$(F32) $(G1X1) -DRECEM_T=8 $(N8) $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t8_n8_sm_bat_x1,$(F32) $(G1X1) -DRECEM_T=8 $(N8) $(SM) $(BAT) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t2_n12_rg_ser,$(F32) $(G1) -DRECEM_T=2 -DRECEM_NWARP=12 $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t2_n12_sm_ser,$(F32) $(G1) -DRECEM_T=2 -DRECEM_NWARP=12 $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t2_n12_tm_ser,$(F32) $(G1) -DRECEM_T=2 -DRECEM_NWARP=12 $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t2_n16_rg_ser,$(F32) $(G1) -DRECEM_T=2 -DRECEM_NWARP=16 $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t2_n16_sm_ser,$(F32) $(G1) -DRECEM_T=2 -DRECEM_NWARP=16 $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t2_n16_tm_ser,$(F32) $(G1) -DRECEM_T=2 -DRECEM_NWARP=16 $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4_t2_n16_rg_ser,$(F32) $(G1) -DRECEM_T=2 -DRECEM_NWARP=16 $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t2_n12_rg_ser,$(F32) $(G1) -DRECEM_T=2 -DRECEM_NWARP=12 $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t2_n4_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p4_t2_n16_tm_ser,$(F32) $(G1) -DRECEM_T=2 -DRECEM_NWARP=16 $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t2_n4_sm_ser,$(F32) $(G1) -DRECEM_T=2 $(N4) $(SM) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p4_t2_n4_rg_bat,$(F32) $(G1) -DRECEM_T=2 $(N4) $(RG) $(BAT) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p4_t5_n4_rg_ser,$(F32) $(G1) -DRECEM_T=5 $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=2))

$(eval $(call RECEM_RULE,p4z100_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=100 $(STK0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4z102_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=102 $(STK0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4z154_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=154 $(STK0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4z096_t2_n16_rg_ser,$(F32) $(G1) -DRECEM_T=2 -DRECEM_NWARP=16 $(RG) $(SER) $(O4) -DRECEM_ZSEG=96 $(STK0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4z125_t2_n12_rg_ser,$(F32) $(G1) -DRECEM_T=2 -DRECEM_NWARP=12 $(RG) $(SER) $(O4) -DRECEM_ZSEG=125 $(STK0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4z122_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=122 $(STK0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4z244_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=244 $(STK0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4z488_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=488 $(STK0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4z163_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=163 $(STK0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4z230_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=230 $(STK0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4z246_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=246 $(STK0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4z492_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=492 $(STK0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_VOID,t8_n4_erosion,$(F32) $(G1) -DRECEM_T=8 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,opform2,$(F32) $(G1) -DRECEM_T=2 $(N4) $(RG) $(SER) -DRECEM_OPFORM=2 -DRECEM_MINCTA=2))
$(eval $(call RECEM_VOID,rad3_scope,$(F32) -DRECEM_RAD=3 -DRECEM_RTX=2 -DRECEM_RTY=8 -DRECEM_RTZ=8 -DRECEM_TMA_DEPTH=8 $(N4) -DRECEM_T=2 $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,sched_ful,$(F32) $(G1) -DRECEM_T=2 $(N4) $(RG) -DRECEM_SCHED=3 $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_VOIDR,f64_r2_tm,$(F64) $(R2M) -DRECEM_T=2 $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,t8_n8_sm_x2_capacity,$(F32) $(G1) -DRECEM_T=8 $(N8) $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4z162_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=162 $(STK0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4z243_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=243 $(STK0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4z486_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=486 $(STK0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4z236_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=236 $(STK0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4z233_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=233 $(STK0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4z226_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=226 $(STK0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,stk1_p4z226_w5_t2_n8_rg_ser,$(F32) $(G1W) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=226 $(STK0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,stk3_p4z226_bar2_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=226 -DRECEM_MBAR_INIT_WARPS=2 -DRECEM_SKIP_PROLOGUE_WAITS=0 -DRECEM_GUARD_RING=0 -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,stk4_p4z226_bar2_nowait_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=226 -DRECEM_MBAR_INIT_WARPS=2 -DRECEM_SKIP_PROLOGUE_WAITS=1 -DRECEM_GUARD_RING=0 -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,stk5_p4z226_bar2_nowait_guard_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=226 -DRECEM_MBAR_INIT_WARPS=2 -DRECEM_SKIP_PROLOGUE_WAITS=1 -DRECEM_GUARD_RING=1 -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,stk6_p4z226_bar2_nowait_guard_trim_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=226 -DRECEM_MBAR_INIT_WARPS=2 -DRECEM_SKIP_PROLOGUE_WAITS=1 -DRECEM_GUARD_RING=1 -DRECEM_TRIM_CQ_PROLOGUE=1 -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,stk7_p4z226_bar2_nowait_guard_pool_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=226 -DRECEM_MBAR_INIT_WARPS=2 -DRECEM_SKIP_PROLOGUE_WAITS=1 -DRECEM_GUARD_RING=1 -DRECEM_EXACT_MBAR_POOL=1 -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4z222_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=222 $(STK0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4z227_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=227 $(STK0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4z225_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_ZSEG=225 $(STK0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4_t2_n8_tm_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t2_n12_tm_ser,$(F32) $(G1) -DRECEM_T=2 -DRECEM_NWARP=12 $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))

.PHONY: all voids gate audit exitaudit sass clean regs
all: $(ALL)
voids: $(VOIDS)
sass: all
	@for b in $(patsubst $(BUILD)/%,%,$(ALL)); do $(CUOBJDUMP) -sass $(BUILD)/$$b > $(BUILD)/$$b.sass; done; echo "sass done"

audit: sass
	@./gate_effective_sass.sh $(patsubst $(BUILD)/%,%,$(ALL))
exitaudit:
	@echo "== source exit audit =="
	@printf "  __global__ kernels                 : %s\n" "$$(grep -c '__global__' kernel.cuh)"
	@printf "  'return' statements in the kernel  : %s  (0 => ONE exit path)\n" \
	  "$$(awk '/^recem_stencil\(/,/^}/' kernel.cuh | grep -cE '^\s*return\b' || true)"
	@printf "  drain (tm_wait_st+ld) before dealloc: %s\n" \
	  "$$(grep -c 'tm_wait_st(); tm_wait_ld();' kernel.cuh)"
	@printf "  tm_dealloc sites                   : %s (all under BUFK==BUF_TMEM at the single exit)\n" \
	  "$$(grep -c 'tm_dealloc(' kernel.cuh)"
	@printf "  dead code (#if 0 / if (false))     : %s  (must be 0)\n" \
	  "$$(grep -cE '#if 0|if \(false\)' kernel.cuh || true)"
regs:
	@for f in $(BUILD)/ptxas_*.log; do printf "%-34s " "$$(basename $$f .log | sed s/ptxas_//)"; \
	  grep -oE "Used [0-9]+ registers" $$f | tail -1 | tr -d '\n'; \
	  s=$$(grep -oE "[1-9][0-9]* bytes (stack frame|spill stores|spill loads)" $$f | tr '\n' ' '); \
	  if [ -n "$$s" ]; then printf "  SPILL %s" "$$s"; else printf "  spills=0"; fi; echo; done
gate: all voids
	./gate_correctness_full.sh

clean:
	rm -rf $(BUILD)
