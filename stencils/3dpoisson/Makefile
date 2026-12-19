# Builds the 3D Poisson stencil (19-point, radius 1) kernel:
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
AUDIT_INC := -I.. -I../../common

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

define RECEM_VOID
$(BUILD)/void_$(1).log: $(SRC)
	@mkdir -p $(BUILD)
	@if $(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o /dev/null $(LIBS) > $$@ 2>&1; then \
	   printf "%-32s *** FAIL: the forbidden configuration COMPILED - its refusal is missing\n" "VOID-A $(1)"; \
	   exit 1; \
	 elif grep -q 'static assertion failed' $$@; then \
	   printf "%-32s refused OK: " "VOID-A $(1)"; \
	   grep -oE 'static assertion failed[^\n]*' $$@ | head -1 | cut -c1-70; \
	 else \
	   printf "%-32s *** FAIL: build failed but NOT via static_assert (see $$@)\n" "VOID-A $(1)"; \
	   exit 1; \
	 fi
VOIDS += $(BUILD)/void_$(1).log
endef

define RECEM_VOIDE
$(BUILD)/voide_$(1).log: $(SRC)
	@mkdir -p $(BUILD)
	@if $(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o /dev/null $(LIBS) > $$@ 2>&1; then \
	   printf "%-32s *** FAIL: the forbidden configuration COMPILED - its #error guard is missing\n" "VOID-E $(1)"; \
	   exit 1; \
	 elif grep -q '#error' $$@ || grep -qi 'error:.*RETIRED' $$@; then \
	   printf "%-32s refused OK (#error): " "VOID-E $(1)"; \
	   grep -oE 'error:[^\n]*' $$@ | head -1 | cut -c1-64; \
	 else \
	   printf "%-32s *** FAIL: build failed but NOT via the #error guard (see $$@)\n" "VOID-E $(1)"; \
	   exit 1; \
	 fi
VOIDS += $(BUILD)/voide_$(1).log
endef

define RECEM_COMPILEOK
$(BUILD)/comp_$(1).log: $(SRC)
	@mkdir -p $(BUILD)
	@if $(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o /dev/null $(LIBS) > $$@ 2>&1; then \
	   printf "%-32s builds OK: " "COMPILE-ONLY $(1)"; \
	   m=$$$$(grep -oE 'Used [0-9]+ registers' $$@ | tail -1); \
	   if [ -z "$$$$m" ]; then m="*** (NO PTXAS LINE: the compile-only probe reported no register count)"; fi; \
	   echo "$$$$m"; \
	 else \
	   printf "%-32s *** FAIL: compile-only probe did not build (see $$@)\n" "COMPILE-ONLY $(1)"; \
	   exit 1; \
	 fi
VOIDS += $(BUILD)/comp_$(1).log
endef

define RECEM_VOIDR
$(BUILD)/voidr_$(1): $(SRC)
	@mkdir -p $(BUILD)
	@$(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o $$@ $(LIBS) 2> $(BUILD)/ptxas_voidr_$(1).log \
	  || { printf "%-32s *** FAIL: VOID-R configuration did not build (see $(BUILD)/ptxas_voidr_$(1).log)\n" "VOID-R $(1)"; exit 1; }
	@printf "%-32s recorded: " "VOID-R $(1)"
	@grep -oE 'Used [0-9]+ registers' $(BUILD)/ptxas_voidr_$(1).log | tail -1 | tr -d '\n'
	@printf " | spills: "
	@grep -oE '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' $(BUILD)/ptxas_voidr_$(1).log | tr '\n' ' ' | grep . || printf "none"
	@echo
VOIDRS += $(BUILD)/voidr_$(1)
endef

F32:=-DRECEM_F64=0
F64:=-DRECEM_F64=1
G1  :=-DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=4 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4
G1W :=-DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=4 -DRECEM_RTZ=5 -DRECEM_TMA_DEPTH=5
G1X1:=-DRECEM_RAD=1 -DRECEM_RTX=1 -DRECEM_RTY=4 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4
G1Y8:=-DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=8 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4
G1W6:=-DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=4 -DRECEM_RTZ=6 -DRECEM_TMA_DEPTH=6
G1Y5:=-DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=5 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4
G1Y6:=-DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=6 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4
G1Y7 :=-DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=7  -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4
G1Y10:=-DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=10 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4
G1Y11:=-DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=11 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4
G1Y12:=-DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=12 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4
G1Y13:=-DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=13 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4
N4 :=-DRECEM_NWARP=4
N8 :=-DRECEM_NWARP=8
N12:=-DRECEM_NWARP=12
N16:=-DRECEM_NWARP=16
RG :=-DRECEM_BUF=2
SM :=-DRECEM_BUF=1
TM :=
SER:=-DRECEM_SCHED=0
BAT:=-DRECEM_SCHED=1
SRX:=-DRECEM_SCHED=2
O0 :=-DRECEM_OPFORM=0
O4 :=-DRECEM_OPFORM=4
M0 :=-DRECEM_PIPELINE_UNROLL=1
BAR2  :=-DRECEM_MBAR_INIT_WARPS=2
NOWAIT:=-DRECEM_SKIP_PROLOGUE_WAITS=1
GUARD :=-DRECEM_GUARD_RING=1
TRIM  :=-DRECEM_TRIM_CQ_PROLOGUE=1
POOL  :=-DRECEM_EXACT_MBAR_POOL=1
Z246  :=-DRECEM_ZSEG=246
Z484  :=-DRECEM_ZSEG=484
SEG1  :=-DRECEM_TM_SEG=1
SEG2  :=-DRECEM_TM_SEG=2

$(eval $(call RECEM_VOID,t1_no_cq_war_guard,$(F32) $(G1) -DRECEM_T=1 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))

$(eval $(call RECEM_RULE,s_t2_n4_tm_ser,$(F32) $(G1) -DRECEM_T=2 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t2_n4_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t2_n4_sm_ser,$(F32) $(G1) -DRECEM_T=2 $(N4) $(SM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t2_n4_tm_bat,$(F32) $(G1) -DRECEM_T=2 $(N4) $(TM) $(BAT) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t2_n4_rg_bat,$(F32) $(G1) -DRECEM_T=2 $(N4) $(RG) $(BAT) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t2_n4_sm_bat,$(F32) $(G1) -DRECEM_T=2 $(N4) $(SM) $(BAT) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t2_n4_tm_serx,$(F32) $(G1) -DRECEM_T=2 $(N4) $(TM) $(SRX) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t2_n4_rg_serx,$(F32) $(G1) -DRECEM_T=2 $(N4) $(RG) $(SRX) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t2_n4_sm_serx,$(F32) $(G1) -DRECEM_T=2 $(N4) $(SM) $(SRX) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t2_n4_rg_ser_M0,$(F32) $(G1) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) $(M0) -DRECEM_MINCTA=2))

$(eval $(call RECEM_RULE,s_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t2_n8_sm_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t2_n8_tm_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t2_n12_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N12) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t2_n12_sm_ser,$(F32) $(G1) -DRECEM_T=2 $(N12) $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t2_n12_tm_ser,$(F32) $(G1) -DRECEM_T=2 $(N12) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t2_n16_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N16) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t2_n16_sm_ser,$(F32) $(G1) -DRECEM_T=2 $(N16) $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t2_n16_tm_ser,$(F32) $(G1) -DRECEM_T=2 $(N16) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_w5_t2_n8_rg_ser,$(F32) $(G1W) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,s_t5_n4_rg_ser,$(F32) $(G1) -DRECEM_T=5 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t5_n4_sm_ser,$(F32) $(G1) -DRECEM_T=5 $(N4) $(SM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t5_n4_tm_ser,$(F32) $(G1) -DRECEM_T=5 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t5_n4_rg_bat,$(F32) $(G1) -DRECEM_T=5 $(N4) $(RG) $(BAT) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t5_n4_sm_bat,$(F32) $(G1) -DRECEM_T=5 $(N4) $(SM) $(BAT) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t5_n4_tm_bat,$(F32) $(G1) -DRECEM_T=5 $(N4) $(TM) $(BAT) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_t8_n8_rg_ser,$(F32) $(G1) -DRECEM_T=8 $(N8) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t8_n8_tm_ser,$(F32) $(G1) -DRECEM_T=8 $(N8) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t8_n8_rg_bat,$(F32) $(G1) -DRECEM_T=8 $(N8) $(RG) $(BAT) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t8_n8_tm_bat,$(F32) $(G1) -DRECEM_T=8 $(N8) $(TM) $(BAT) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t8_n8_tm_serx,$(F32) $(G1) -DRECEM_T=8 $(N8) $(TM) $(SRX) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t8_n8_sm_ser_x1,$(F32) $(G1X1) -DRECEM_T=8 $(N8) $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t8_n8_sm_bat_x1,$(F32) $(G1X1) -DRECEM_T=8 $(N8) $(SM) $(BAT) $(O0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,s_hyg_bar2_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O0) $(BAR2) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_hyg_nowait_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O0) $(NOWAIT) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_hyg_guard_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O0) $(GUARD) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_hyg_trim_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O0) $(TRIM) $(NOWAIT) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_hyg_pool_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O0) $(POOL) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_hyg_stack_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O0) $(BAR2) $(NOWAIT) $(GUARD) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_hyg_stack_t2_n8_tm_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(TM) $(SER) $(O0) $(BAR2) $(NOWAIT) $(GUARD) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t5_n8_rg_ser,$(F32) $(G1) -DRECEM_T=5 $(N8) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t5_n8_tm_ser,$(F32) $(G1) -DRECEM_T=5 $(N8) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t5_n12_rg_ser,$(F32) $(G1) -DRECEM_T=5 $(N12) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t5_n12_tm_ser,$(F32) $(G1) -DRECEM_T=5 $(N12) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t5_n16_rg_ser,$(F32) $(G1) -DRECEM_T=5 $(N16) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_y8_t2_n4_rg_ser,$(F32) $(G1Y8) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_y8_t2_n4_tm_ser,$(F32) $(G1Y8) -DRECEM_T=2 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_y8_t5_n4_tm_ser,$(F32) $(G1Y8) -DRECEM_T=5 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_w5_t2_n4_rg_ser,$(F32) $(G1W) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_w5_t2_n4_tm_ser,$(F32) $(G1W) -DRECEM_T=2 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_w5_t5_n4_rg_ser,$(F32) $(G1W) -DRECEM_T=5 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_w5_t5_n4_tm_ser,$(F32) $(G1W) -DRECEM_T=5 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_w6_t2_n4_rg_ser,$(F32) $(G1W6) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_w6_t2_n4_tm_ser,$(F32) $(G1W6) -DRECEM_T=2 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_w6_t5_n4_rg_ser,$(F32) $(G1W6) -DRECEM_T=5 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,s_w6_t5_n4_tm_ser,$(F32) $(G1W6) -DRECEM_T=5 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))

$(eval $(call RECEM_RULE,s_w5_t2_n8_tm_ser,$(F32) $(G1W) -DRECEM_T=2 $(N8) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_t5_n8_sm_ser,$(F32) $(G1) -DRECEM_T=5 $(N8) $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,s_hyg_bar2_nowait_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O0) $(BAR2) $(NOWAIT) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_hyg_stack_trim_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O0) $(BAR2) $(NOWAIT) $(GUARD) $(TRIM) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,s_hyg_stack_pool_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O0) $(BAR2) $(NOWAIT) $(GUARD) $(POOL) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4_t2_n4_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p4_t2_n4_tm_ser,$(F32) $(G1) -DRECEM_T=2 $(N4) $(TM) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p4_t2_n4_sm_ser,$(F32) $(G1) -DRECEM_T=2 $(N4) $(SM) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p4_t2_n4_rg_bat,$(F32) $(G1) -DRECEM_T=2 $(N4) $(RG) $(BAT) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p4_t2_n4_tm_serx,$(F32) $(G1) -DRECEM_T=2 $(N4) $(TM) $(SRX) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p4_t2_n8_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t2_n8_tm_ser,$(F32) $(G1) -DRECEM_T=2 $(N8) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t2_n12_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N12) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t2_n16_rg_ser,$(F32) $(G1) -DRECEM_T=2 $(N16) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t2_n12_tm_ser,$(F32) $(G1) -DRECEM_T=2 $(N12) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t2_n16_tm_ser,$(F32) $(G1) -DRECEM_T=2 $(N16) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t5_n4_rg_ser,$(F32) $(G1) -DRECEM_T=5 $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p4_t5_n4_tm_ser,$(F32) $(G1) -DRECEM_T=5 $(N4) $(TM) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p4_t8_n8_rg_ser,$(F32) $(G1) -DRECEM_T=8 $(N8) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t8_n8_tm_ser,$(F32) $(G1) -DRECEM_T=8 $(N8) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4_y8_t2_n4_rg_ser,$(F32) $(G1Y8) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p4_y8_t2_n4_tm_ser,$(F32) $(G1Y8) -DRECEM_T=2 $(N4) $(TM) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p4_t5_n12_rg_ser,$(F32) $(G1) -DRECEM_T=5 $(N12) $(RG) $(SER) $(O4) -DRECEM_O4_WIN=1 -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t5_n12_tm_ser,$(F32) $(G1) -DRECEM_T=5 $(N12) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4_t4_n4_rg_ser,$(F32) $(G1) -DRECEM_T=4 $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p4_t4_n8_rg_ser,$(F32) $(G1) -DRECEM_T=4 $(N8) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t4_n12_rg_ser,$(F32) $(G1) -DRECEM_T=4 $(N12) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4_y5_t4_n16_rg_ser,$(F32) $(G1Y5) -DRECEM_T=4 $(N16) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_y8_t4_n8_rg_ser,$(F32) $(G1Y8) -DRECEM_T=4 $(N8) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4_t4_n8_tm_ser,$(F32) $(G1) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t4_n8_tm_m2,$(F32) $(G1) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p4_t4_n12_tm_ser,$(F32) $(G1) -DRECEM_T=4 $(N12) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t4_n16_tm_ser,$(F32) $(G1) -DRECEM_T=4 $(N16) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_y8_t4_n8_tm_ser,$(F32) $(G1Y8) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4_t4_n8_sm_ser,$(F32) $(G1) -DRECEM_T=4 $(N8) $(SM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t4_n12_sm_rl1,$(F32) $(G1) -DRECEM_T=4 $(N12) $(SM) $(SER) $(O4) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4_y5_t4_n16_rg_z246,$(F32) $(G1Y5) -DRECEM_T=4 $(N16) $(RG) $(SER) $(O4) $(Z246) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4_t5_n16_rg_ser,$(F32) $(G1) -DRECEM_T=5 $(N16) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_y6_t5_n12_rg_ser,$(F32) $(G1Y6) -DRECEM_T=5 $(N12) $(RG) $(SER) $(O4) -DRECEM_O4_WIN=1 -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4_y5_t4_n16_rg_z484,$(F32) $(G1Y5) -DRECEM_T=4 $(N16) $(RG) $(SER) $(O4) $(Z484) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_y8_t4_n8_tm_z246,$(F32) $(G1Y8) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z246) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_y8_t4_n8_tm_z484,$(F32) $(G1Y8) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z484) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t5_n16_rg_z246,$(F32) $(G1) -DRECEM_T=5 $(N16) $(RG) $(SER) $(O4) $(Z246) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_y8_t4_n8_rg_z246,$(F32) $(G1Y8) -DRECEM_T=4 $(N8) $(RG) $(SER) $(O4) $(Z246) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_y8_t4_n8_rg_z484,$(F32) $(G1Y8) -DRECEM_T=4 $(N8) $(RG) $(SER) $(O4) $(Z484) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p4_y8_t4_n8_rg_w1,$(F32) $(G1Y8) -DRECEM_T=4 $(N8) $(RG) $(SER) $(O4) -DRECEM_O4_WIN=1 -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_y8_t4_n8_tm_w1,$(F32) $(G1Y8) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) -DRECEM_O4_WIN=1 -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_z61_t4_n16_tm_ser,$(F32) $(G1) -DRECEM_ZSEG=61 -DRECEM_T=4 $(N16) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_z61_t5_n12_rg_ser,$(F32) $(G1) -DRECEM_ZSEG=61 -DRECEM_T=5 $(N12) $(RG) $(SER) $(O4) -DRECEM_O4_WIN=1 -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_z61_t5_n12_tm_ser,$(F32) $(G1) -DRECEM_ZSEG=61 -DRECEM_T=5 $(N12) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p4_t5_n8_sm_ser,$(F32) $(G1) -DRECEM_T=5 $(N8) $(SM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p2_y8_t5_n12_rg_spill,$(F32) $(G1Y8) -DRECEM_T=5 $(N12) $(RG) $(SER) $(O4) -DRECEM_O4_WIN=1 -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,s_t4_n12_rg_ser,$(F32) $(G1) -DRECEM_T=4 $(N12) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_VOID,opform4_rtx1,$(F32) -DRECEM_RAD=1 -DRECEM_RTX=1 -DRECEM_RTY=4 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4 -DRECEM_T=2 $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_VOID,opform4_f64,$(F64) $(G1) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_VOID,opform2,$(F32) $(G1) -DRECEM_T=2 $(N4) $(RG) $(SER) -DRECEM_OPFORM=2 -DRECEM_MINCTA=2))
$(eval $(call RECEM_VOID,rad2_scope,$(F32) -DRECEM_RAD=2 -DRECEM_RTX=1 -DRECEM_RTY=2 -DRECEM_RTZ=6 -DRECEM_TMA_DEPTH=6 -DRECEM_NWARP=8 -DRECEM_T=2 $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,sched_ful,$(F32) $(G1) -DRECEM_T=2 $(N4) $(RG) -DRECEM_SCHED=3 $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_VOID,t8_n4_erosion,$(F32) $(G1) -DRECEM_T=8 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,roll_tier_on_reg,$(F32) $(G1) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) -DRECEM_TEMPORAL_UNROLL=0 -DRECEM_MINCTA=2))
$(eval $(call RECEM_VOID,trim_without_nowait,$(F32) $(G1) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O0) $(TRIM) -DRECEM_MINCTA=1))
$(eval $(call RECEM_COMPILEOK,f64_t2_n4_tm,$(F64) $(G1) -DRECEM_T=2 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_VOIDR,t8_n8_sm_x2_capacity,$(F32) $(G1) -DRECEM_T=8 $(N8) $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,t5_n12_rg_o4_win0_spill,$(F32) $(G1) -DRECEM_T=5 $(N12) $(RG) $(SER) $(O4) -DRECEM_O4_WIN=0 -DRECEM_MINCTA=1))

EXP_FMA := 5
EXP_MK  := 11
EXP_BC  := 5
EXP_SP  := 7
EXP_PK  := 10
EXP_VS  := 2
EXP_VO  := 2

$(eval $(call RECEM_VOID,p0_t5_n16_tm_alloc,$(F32) $(G1) -DRECEM_T=5 $(N16) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,p0_t8_n12_tm_alloc,$(F32) $(G1) -DRECEM_T=8 $(N12) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,p0_t8_n16_tm_alloc,$(F32) $(G1) -DRECEM_T=8 $(N16) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p0_t8_n12_rg_spill,$(F32) $(G1) -DRECEM_T=8 $(N12) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p0_t8_n16_rg_spill,$(F32) $(G1) -DRECEM_T=8 $(N16) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p0_y8_t5_n4_rg_spill,$(F32) $(G1Y8) -DRECEM_T=5 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_VOIDR,p0_t5_n12_sm_capacity,$(F32) $(G1) -DRECEM_T=5 $(N12) $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_VOID,p2_y6_t4_n12_tm_alloc,$(F32) $(G1Y6) -DRECEM_T=4 $(N12) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,p2_y8_t4_n12_tm_alloc,$(F32) $(G1Y8) -DRECEM_T=4 $(N12) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,p2_y8_t5_n8_tm_alloc,$(F32) $(G1Y8) -DRECEM_T=5 $(N8) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,p2_y5_t4_n16_tm_alloc,$(F32) $(G1Y5) -DRECEM_T=4 $(N16) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p2_y10_t4_n8_rg_spill,$(F32) -DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=10 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4 -DRECEM_T=4 $(N8) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p2_y12_t4_n8_rg_spill,$(F32) -DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=12 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4 -DRECEM_T=4 $(N8) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p2_y7_t4_n16_rg_rl1_spill,$(F32) -DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=7 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4 -DRECEM_T=4 $(N16) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,p2_y10_t4_n8_tm_alloc,$(F32) -DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=10 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4 -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p2_y6_t4_n12_rg_spill,$(F32) $(G1Y6) -DRECEM_T=4 $(N12) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p2_y8_t4_n12_rg_spill,$(F32) $(G1Y8) -DRECEM_T=4 $(N12) $(RG) $(SER) $(O4) -DRECEM_O4_WIN=1 -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p2_y6_t4_n16_rg_rl1_spill,$(F32) $(G1Y6) -DRECEM_T=4 $(N16) $(RG) $(SER) $(O4) -DRECEM_O4_WIN=1 -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p2_y6_t5_n16_rg_rl1_spill,$(F32) $(G1Y6) -DRECEM_T=5 $(N16) $(RG) $(SER) $(O4) -DRECEM_O4_WIN=1 -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p2_y8_t5_n8_rg_spill,$(F32) $(G1Y8) -DRECEM_T=5 $(N8) $(RG) $(SER) $(O4) -DRECEM_O4_WIN=1 -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p2_t4_n12_sm_capacity,$(F32) $(G1) -DRECEM_T=4 $(N12) $(SM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p2_t4_n16_sm_capacity,$(F32) $(G1) -DRECEM_T=4 $(N16) $(SM) $(SER) $(O4) -DRECEM_MINCTA=1))

.PHONY: all voids voidrs gate audit exitaudit configtie sass clean regs
sass: all
	@for b in $(patsubst $(BUILD)/%,%,$(ALL)); do $(CUOBJDUMP) -sass $(BUILD)/$$b > $(BUILD)/$$b.sass; done; echo "sass done"

$(BUILD)/gate_correctness_config_audit: gate_correctness_config_audit.cu kernel.cuh config.h Makefile
	@mkdir -p $(BUILD)
	$(NVCC) -O2 -std=c++17 --expt-relaxed-constexpr $(ARCH_A) $(AUDIT_INC) gate_correctness_config_audit.cu -o $@ -lcuda
configtie: $(BUILD)/gate_correctness_config_audit
	@./$(BUILD)/gate_correctness_config_audit

audit: sass
	@./gate_effective_sass.sh $(patsubst $(BUILD)/%,%,$(ALL))
exitaudit:
	@echo "== source exit audit =="; fail=0; \
	k=$$(grep -c '__global__' kernel.cuh); \
	r=$$(awk '/^recem_stencil\(/,/^}/' kernel.cuh | grep -cE '^\s*return\b' || true); \
	d=$$(grep -c 'tm_wait_st(); tm_wait_ld();' kernel.cuh); \
	z=$$(grep -c 'tm_dealloc(' kernel.cuh); \
	x=$$(grep -cE '#if 0|if \(false\)' kernel.cuh || true); \
	strip() { sed 's://.*::' kernel.cuh; }; \
	c_fma=$$(strip | grep -o 'p2_fma' | wc -l);   c_mk=$$(strip | grep -o 'p2_mk' | wc -l); \
	c_bc=$$(strip | grep -o 'p2_bcast' | wc -l);  c_sp=$$(strip | grep -o 'p2_split' | wc -l); \
	c_pk=$$(strip | grep -o 'PACK2' | wc -l);     c_vs=$$(strip | grep -o 'VECST' | wc -l); \
	c_vo=$$(strip | grep -o 'vecst_ok' | wc -l); \
	o2=$$(strip | grep -c 'asm("fma.rn.f32x2' || true); \
	o0=$$(strip | grep -c 'RECEM_OPFORM == 0 || RECEM_OPFORM == 4' || true); \
	printf "  __global__ kernels                  : %-3s (require 1)\n" "$$k"; [ "$$k" = 1 ] || fail=1; \
	printf "  'return' in the kernel              : %-3s (require 0)\n" "$$r"; [ "$$r" = 0 ] || fail=1; \
	printf "  drain (tm_wait_st+ld) before dealloc: %-3s (require 1)\n" "$$d"; [ "$$d" = 1 ] || fail=1; \
	printf "  tm_dealloc sites                    : %-3s (require 2)\n" "$$z"; [ "$$z" = 2 ] || fail=1; \
	printf "  tm_alloc sites                      : %-3s (require 2)\n" "$$(grep -c 'tm_alloc(' kernel.cuh)"; [ "$$(grep -c 'tm_alloc(' kernel.cuh)" = 2 ] || fail=1; \
	printf "  TMEM addressing sites (tm_cb[tier]) : %-3s (require 4)\n" "$$(grep -c 'tm_cb\[' kernel.cuh)"; [ "$$(grep -c 'tm_cb\[' kernel.cuh)" = 4 ] || fail=1; \
	printf "  retired-knob guard (#error)         : %-3s (require 2)\n" "$$(grep -c 'RECEM_TM_NSEG is RETIRED' kernel.cuh)"; [ "$$(grep -c 'RECEM_TM_NSEG is RETIRED' kernel.cuh)" = 2 ] || fail=1; \
	printf "  alloc modes admitted                : %-3s (require 1)\n" "$$(grep -c 'RECEM_TM_SEG == 0 || RECEM_TM_SEG == 1 || RECEM_TM_SEG == 2' kernel.cuh)"; [ "$$(grep -c 'RECEM_TM_SEG == 0 || RECEM_TM_SEG == 1 || RECEM_TM_SEG == 2' kernel.cuh)" = 1 ] || fail=1; \
	printf "  tm_relinquish sites                 : %-3s (require 2)\n" "$$(grep -c 'tm_relinquish(' kernel.cuh)"; [ "$$(grep -c 'tm_relinquish(' kernel.cuh)" = 2 ] || fail=1; \
	printf "  dead code (#if 0 / if (false))      : %-3s (require 0)\n" "$$x"; [ "$$x" = 0 ] || fail=1; \
	printf "  o4 code seams                      : p2_fma=%s/%s p2_mk=%s/%s p2_bcast=%s/%s p2_split=%s/%s PACK2=%s/%s VECST=%s/%s vecst_ok=%s/%s\n" \
	  "$$c_fma" "$(EXP_FMA)" "$$c_mk" "$(EXP_MK)" "$$c_bc" "$(EXP_BC)" "$$c_sp" "$(EXP_SP)" "$$c_pk" "$(EXP_PK)" "$$c_vs" "$(EXP_VS)" "$$c_vo" "$(EXP_VO)"; \
	  [ "$$c_fma" = "$(EXP_FMA)" ] && [ "$$c_mk" = "$(EXP_MK)" ] && [ "$$c_bc" = "$(EXP_BC)" ] \
	  && [ "$$c_sp" = "$(EXP_SP)" ] && [ "$$c_pk" = "$(EXP_PK)" ] && [ "$$c_vs" = "$(EXP_VS)" ] \
	  && [ "$$c_vo" = "$(EXP_VO)" ] || { printf "  *** FAIL o4 seam count drift (exact counts: a seam added or lost is a defect)\n"; fail=1; }; \
	printf "  packed FMA asm sites                : %-3s (require 1)\n" "$$o2"; [ "$$o2" = 1 ] || fail=1; \
	printf "  OPFORM admits exactly {0,4}         : %-3s (require 1)\n" "$$o0"; [ "$$o0" = 1 ] || fail=1; \
	if [ $$fail != 0 ]; then echo "EXIT AUDIT FAILED"; exit 1; fi; echo "EXIT AUDIT PASSED"

regs:
	@for f in $(BUILD)/ptxas_*.log; do printf "%-34s " "$$(basename $$f .log | sed s/ptxas_//)"; \
	  grep -oE "Used [0-9]+ registers" $$f | tail -1 | tr -d '\n'; \
	  s=$$(grep -oE "[1-9][0-9]* bytes (stack frame|spill stores|spill loads)" $$f | tr '\n' ' '); \
	  if [ -n "$$s" ]; then printf "  SPILL %s" "$$s"; else printf "  spills=0"; fi; echo; done

$(eval $(call RECEM_RULE,p3_y5_t4_n16_tm_ns_z484,$(F32) $(G1Y5) -DRECEM_T=4 $(N16) $(TM) $(SER) $(O4) $(Z484) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y10_t4_n8_tm_ns_z246,$(F32) $(G1Y10) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z246) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y7_t4_n12_tm_ns_z246,$(F32) $(G1Y7) -DRECEM_T=4 $(N12) $(TM) $(SER) $(O4) $(Z246) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y5_t4_n8_tm_ns_m2_z246,$(F32) $(G1Y5) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z246) $(SEG1) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p3_y8_t4_n8_tm_ns_z246,$(F32) $(G1Y8) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z246) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y5_t4_n16_tm_ns_z246,$(F32) $(G1Y5) -DRECEM_T=4 $(N16) $(TM) $(SER) $(O4) $(Z246) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y5_t4_n16_tm_ns_rl1_z484,$(F32) $(G1Y5) -DRECEM_T=4 $(N16) $(TM) $(SER) $(O4) $(Z484) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y11_t4_n8_tm_ns_z246,$(F32) $(G1Y11) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z246) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y11_t4_n8_tm_ns_z484,$(F32) $(G1Y11) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z484) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y10_t4_n8_tm_ns_z484,$(F32) $(G1Y10) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z484) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y6_t4_n12_tm_ns_z246,$(F32) $(G1Y6) -DRECEM_T=4 $(N12) $(TM) $(SER) $(O4) $(Z246) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y4_t4_n8_tm_ns_m2_z246,$(F32) $(G1) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z246) $(SEG1) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p3_y5_t4_n16_tm_ns_w1_z484,$(F32) $(G1Y5) -DRECEM_T=4 $(N16) $(TM) $(SER) $(O4) -DRECEM_O4_WIN=1 $(Z484) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y7_t4_n12_rg_z246,$(F32) $(G1Y7) -DRECEM_T=4 $(N12) $(RG) $(SER) $(O4) $(Z246) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y5_t4_n16_rg_rl1_z484,$(F32) $(G1Y5) -DRECEM_T=4 $(N16) $(RG) $(SER) $(O4) $(Z484) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,p3_y10_t4_n12_tm_alloc,$(F32) $(G1Y10) -DRECEM_T=4 $(N12) $(TM) $(SER) $(O4) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,p3_y8_t4_n16_tm_alloc,$(F32) $(G1Y8) -DRECEM_T=4 $(N16) $(TM) $(SER) $(O4) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,p3_y13_t4_n8_tm_alloc,$(F32) $(G1Y13) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,p3_y5_t4_n16_tm_noseg,$(F32) $(G1Y5) -DRECEM_T=4 $(N16) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,p3_rollt_tm_ns,$(F32) $(G1Y8) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(SEG1) -DRECEM_TEMPORAL_UNROLL=0 -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p3_y7_t4_n16_tm_ns_rl1,$(F32) $(G1Y7) -DRECEM_T=4 $(N16) $(TM) $(SER) $(O4) $(Z484) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p3_y6_t4_n16_tm_ns_rl1,$(F32) $(G1Y6) -DRECEM_T=4 $(N16) $(TM) $(SER) $(O4) $(Z484) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p3_y12_t4_n8_tm_ns,$(F32) $(G1Y12) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z246) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p3_y8_t4_n12_tm_ns,$(F32) $(G1Y8) -DRECEM_T=4 $(N12) $(TM) $(SER) $(O4) $(Z246) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p3_y6_t4_n8_tm_ns_m2,$(F32) $(G1Y6) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z246) $(SEG1) -DRECEM_MINCTA=2))

$(eval $(call RECEM_RULE,p3_y11_t4_n8_tm_ns_rl1_z484,$(F32) $(G1Y11) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z484) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p3_y11_t4_n8_rg_rl1_z484,$(F32) $(G1Y11) -DRECEM_T=4 $(N8) $(RG) $(SER) $(O4) $(Z484) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y7_t4_n12_tm_ns_rl1_z484,$(F32) $(G1Y7) -DRECEM_T=4 $(N12) $(TM) $(SER) $(O4) $(Z484) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y7_t4_n12_rg_rl1_z484,$(F32) $(G1Y7) -DRECEM_T=4 $(N12) $(RG) $(SER) $(O4) $(Z484) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y10_t4_n8_tm_ns_rl1_z484,$(F32) $(G1Y10) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z484) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p3_y8_t4_n12_tm_ns_rl1,$(F32) $(G1Y8) -DRECEM_T=4 $(N12) $(TM) $(SER) $(O4) $(Z484) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p3_y12_t4_n8_tm_ns_rl1,$(F32) $(G1Y12) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z484) $(SEG1) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p3_y7_t4_n12_rg_z484,$(F32) $(G1Y7) -DRECEM_T=4 $(N12) $(RG) $(SER) $(O4) $(Z484) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y8_t4_n8_tm_s2_z246,$(F32) $(G1Y8) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z246) $(SEG2) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y6_t4_n12_tm_s2_z484,$(F32) $(G1Y6) -DRECEM_T=4 $(N12) $(TM) $(SER) $(O4) $(Z484) $(SEG2) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y7_t4_n12_tm_s2_z484,$(F32) $(G1Y7) -DRECEM_T=4 $(N12) $(TM) $(SER) $(O4) $(Z484) $(SEG2) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y7_t4_n12_tm_s2_rl1_z484,$(F32) $(G1Y7) -DRECEM_T=4 $(N12) $(TM) $(SER) $(O4) $(Z484) $(SEG2) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y4_t4_n8_tm_s2_m2_z484,$(F32) $(G1) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z484) $(SEG2) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p3_y9_t4_n8_tm_ns_z484,$(F32) -DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=9 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=4 -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z484) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y10_t4_n8_tm_ns_bat_z484,$(F32) $(G1Y10) -DRECEM_T=4 $(N8) $(TM) $(BAT) $(O4) $(Z484) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p3_y10_t4_n8_tm_ns_le6_z484,$(F32) -DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=10 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=6 -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(Z484) $(SEG1) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDR,p3_y7_t4_n12_tm_s2_le6,$(F32) -DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=7 -DRECEM_RTZ=4 -DRECEM_TMA_DEPTH=6 -DRECEM_T=4 $(N12) $(TM) $(SER) $(O4) $(Z484) $(SEG2) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,p3_y5_t4_n16_tm_s2_alloc,$(F32) $(G1Y5) -DRECEM_T=4 $(N16) $(TM) $(SER) $(O4) $(SEG2) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,p3_y10_t4_n8_tm_s2_alloc,$(F32) $(G1Y10) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) $(SEG2) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOIDE,p3_retired_nseg_name,$(F32) $(G1Y8) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) -DRECEM_TM_NSEG=1 -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,p3_tm_seg_domain,$(F32) $(G1Y8) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O4) -DRECEM_TM_SEG=3 -DRECEM_MINCTA=1))

all: $(ALL)
voids: $(VOIDS) $(VOIDRS)
voidrs: $(VOIDRS)

gate: all voids
	./gate_correctness_full.sh

clean:
	rm -rf $(BUILD)
