# Builds the 3D star stencil (radius 1 to 4) kernel:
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
	@echo "$(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o $(BUILD)/$(1) $(LIBS)" >> $(BUILD)/build_cmds.log
	$(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o $$@ $(LIBS) 2> $(BUILD)/ptxas_$(1).log
	@printf "%-46s " "$(1)"; grep -E "Used [0-9]+ registers" $(BUILD)/ptxas_$(1).log | tail -1 || true
	@if grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' $(BUILD)/ptxas_$(1).log; then \
	   b=$$$$(grep -oE '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' $(BUILD)/ptxas_$(1).log | tr '\n' ' '); \
	   printf "*** SPILL: %s %s-- RECORDED, NOT QUOTABLE (the audit and the campaign engine refuse it; the build does not)\n" "$(1)" "$$$$b"; fi
ALL += $(BUILD)/$(1)
endef
define RECEM_VOID
$(BUILD)/void_$(1).log: $(SRC)
	@mkdir -p $(BUILD)
	-@$(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o /dev/null $(LIBS) > $$@ 2>&1; \
	  printf "%-46s " "VOID-probe $(1)"; \
	  if grep -qE 'static assertion failed|error: static_assert' $$@; then \
	    grep -oE 'static assertion failed[^\n]*|error: static_assert[^\n]*' $$@ | head -1; \
	  else \
	    printf "*** NOT REFUSED: compiles - "; \
	    grep -oE "Used [0-9]+ registers" $$@ | tail -1 | tr -d '\n'; \
	    s=$$$$(grep -oE '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' $$@ | tr '\n' ' '); \
	    if [ -n "$$$$s" ]; then printf ", VOID-R %s\n" "$$$$s"; \
	    else printf ", 0 spills\n"; fi; \
	  fi
VOIDS += $(BUILD)/void_$(1).log
endef

F32  := -DRECEM_F64=0
R2G  := $(F32) -DRECEM_RAD=2 -DRECEM_RTX=2 -DRECEM_RTY=4 -DRECEM_RTZ=6
BASE := $(R2G) -DRECEM_T=2
TM  := -DRECEM_BUF=0
SM  := -DRECEM_BUF=1
RG  := -DRECEM_BUF=2
SER := -DRECEM_SCHED=0
BAT := -DRECEM_SCHED=1
LE8 := -DRECEM_TMA_DEPTH=8
LE6 := -DRECEM_TMA_DEPTH=6
MM  := -DRECEM_PIPELINE_UNROLL=0
RR  := -DRECEM_TEMPORAL_UNROLL=0
O1  := -DRECEM_OPFORM=1
O2  := -DRECEM_OPFORM=2
N8  := -DRECEM_NWARP=8
N12 := -DRECEM_NWARP=12
N16 := -DRECEM_NWARP=16
OFCMIN := -Xptxas -Ofc=min
OFCMID := -Xptxas -Ofc=mid

$(eval $(call RECEM_RULE,p_n12_tm_ser_o1_L0_le8_m1,$(BASE) $(N12) $(TM) $(SER) $(O1) $(LE8) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_tm_ser_o1_L1_le6_m1,$(BASE) $(N12) $(TM) $(SER) $(O1) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_tm_ser_o1_M_L1_le6_m1,$(BASE) $(N12) $(TM) $(SER) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_tm_bat_o1_M_L1_le6_m1,$(BASE) $(N12) $(TM) $(BAT) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_tm_ser_o2_M_L1_le6_m1,$(BASE) $(N12) $(TM) $(SER) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_tm_bat_o2_M_L1_le6_m1,$(BASE) $(N12) $(TM) $(BAT) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_tm_bat_o1_L1_le6_m1,$(BASE) $(N12) $(TM) $(BAT) $(O1) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_tm_ser_o2_L1_le6_m1,$(BASE) $(N12) $(TM) $(SER) $(O2) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_tm_ser_o1_M_L1_le8_m1,$(BASE) $(N12) $(TM) $(SER) $(O1) $(MM) $(LE8) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_tm_ser_o2_RM_L1_le6_m1,$(BASE) $(N12) $(TM) $(SER) $(O2) $(MM) $(RR) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_tm_ser_o1_M_L0_le8_m1,$(BASE) $(N12) $(TM) $(SER) $(O1) $(MM) $(LE8) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_tm_bat_o2_L1_le6_m1,$(BASE) $(N12) $(TM) $(BAT) $(O2) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_tm_ser_o1_M_L1_le6_m1_ofcmin,$(BASE) $(N12) $(TM) $(SER) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1 $(OFCMIN)))
$(eval $(call RECEM_RULE,p_n12_tm_bat_o1_M_L1_le6_m1_ofcmin,$(BASE) $(N12) $(TM) $(BAT) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1 $(OFCMIN)))

$(eval $(call RECEM_RULE,p_n12_rg_ser_o1_M_L1_le6_m1,$(BASE) $(N12) $(RG) $(SER) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_rg_bat_o1_M_L1_le6_m1,$(BASE) $(N12) $(RG) $(BAT) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_rg_ser_o2_M_L1_le6_m1,$(BASE) $(N12) $(RG) $(SER) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_sm_ser_o1_M_L1_le6_m1,$(BASE) $(N12) $(SM) $(SER) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p_n8_tm_ser_o1_L0_le8_m1,$(BASE) $(N8) $(TM) $(SER) $(O1) $(LE8) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n8_tm_ser_o1_M_L1_le6_m1,$(BASE) $(N8) $(TM) $(SER) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n8_tm_bat_o1_M_L1_le6_m1,$(BASE) $(N8) $(TM) $(BAT) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n8_tm_ser_o2_M_L1_le6_m2_ofcmin,$(BASE) $(N8) $(TM) $(SER) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=2 $(OFCMIN)))
$(eval $(call RECEM_RULE,p_n4_tm_ser_o2_M_L1_le6_m3,$(BASE) $(TM) $(SER) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=3))
$(eval $(call RECEM_RULE,p_n8_rg_ser_o2_M_L1_le6_m2,$(BASE) $(N8) $(RG) $(SER) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p_n8_tm_ser_o1_L1_le6_m1,$(BASE) $(N8) $(TM) $(SER) $(O1) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n8_tm_ser_o2_M_L1_le6_m1,$(BASE) $(N8) $(TM) $(SER) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p_n16_tm_ser_o1_M_L1_le6_m1,$(BASE) $(N16) $(TM) $(SER) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n16_tm_ser_o2_M_L1_le6_m1,$(BASE) $(N16) $(TM) $(SER) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n16_tm_ser_o2_M_L1_le6_m1_ofcmin,$(BASE) $(N16) $(TM) $(SER) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=1 $(OFCMIN)))
$(eval $(call RECEM_RULE,p_n16_tm_ser_o1_M_L1_le6_m1_ofcmin,$(BASE) $(N16) $(TM) $(SER) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1 $(OFCMIN)))
$(eval $(call RECEM_RULE,p_n8_tm_ser_o1_M_L1_le6_m2,$(BASE) $(N8) $(TM) $(SER) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=2))
FUL := -DRECEM_SCHED=3
$(eval $(call RECEM_RULE,p_n8_tm_ful_o1_M_L1_le6_m1,$(BASE) $(N8) $(TM) $(FUL) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_tm_ful_o2_M_L1_le6_m1,$(BASE) $(N12) $(TM) $(FUL) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=1))
R3F := -DRECEM_F64=0 -DRECEM_RAD=3 -DRECEM_T=2 -DRECEM_RTX=2 -DRECEM_RTY=4 -DRECEM_RTZ=8 -DRECEM_TMA_DEPTH=8
R4F := -DRECEM_F64=0 -DRECEM_RAD=4 -DRECEM_T=2 -DRECEM_RTX=2 -DRECEM_RTY=4 -DRECEM_RTZ=10 -DRECEM_TMA_DEPTH=10
$(eval $(call RECEM_RULE,p_n8_r3t2_tm_ser_o2_M_L1_m1,$(R3F) $(N8) $(TM) $(SER) $(O2) $(MM) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n8_r4t2_tm_ser_o2_M_L1_m1,$(R4F) $(N8) $(TM) $(SER) $(O2) $(MM) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n16_tm_ser_o2_RM_L1_le6_m1,$(BASE) $(N16) $(TM) $(SER) $(O2) $(MM) $(RR) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n16_rg_ser_o2_M_L1_le6_m1,$(BASE) $(N16) $(RG) $(SER) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n16_rg_ser_o1_M_L1_le6_m1,$(BASE) $(N16) $(RG) $(SER) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n16_tm_bat_o1_M_L1_le6_m1,$(BASE) $(N16) $(TM) $(BAT) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1))

B1  := $(F32) -DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=4 -DRECEM_RTZ=4
$(eval $(call RECEM_RULE,p12_r1_t4_tm_bat_o2_M_L1_le6_m1,$(B1) -DRECEM_T=4 $(N12) $(TM) $(BAT) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p12_r1_t4_tm_ser_o2_M_L1_le6_m1,$(B1) -DRECEM_T=4 $(N12) $(TM) $(SER) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p8_r1_t4_tm_bat_o2_M_L1_le6_m1,$(B1) -DRECEM_T=4 $(N8) $(TM) $(BAT) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,n12_r1_t6_y4,$(B1) -DRECEM_T=6 $(N12) $(TM) $(BAT) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,n12_r2_t3_y4,$(R2G) -DRECEM_T=3 $(N12) $(TM) $(BAT) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,n12_r2_t2_y8,$(F32) -DRECEM_RAD=2 -DRECEM_RTX=2 -DRECEM_RTY=8 -DRECEM_RTZ=6 -DRECEM_T=2 $(N12) $(TM) $(BAT) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,n16_r1_t4_y4,$(B1) -DRECEM_T=4 $(N16) $(TM) $(BAT) $(O2) $(MM) $(LE6) -DRECEM_MINCTA=1))

.PHONY: all voids gate sass clean regs

SASS_BINS ?= $(patsubst $(BUILD)/%,%,$(ALL))
sass:
	@for b in $(SASS_BINS); do \
	  if [ -x $(BUILD)/$$b ]; then $(CUOBJDUMP) -sass $(BUILD)/$$b > $(BUILD)/$$b.sass; fi; done; echo "sass done"

regs:
	@for f in $(BUILD)/ptxas_*.log; do printf "%-52s " "$$(basename $$f .log | sed s/ptxas_//)"; \
	  grep -oE "Used [0-9]+ registers" $$f | tail -1 | tr -d '\n'; \
	  s=$$(grep -oE "[1-9][0-9]* bytes (stack frame|spill stores|spill loads)" $$f | tr '\n' ' '); \
	  if [ -n "$$s" ]; then printf "  SPILL %s" "$$s"; else printf "  spills=0"; fi; echo; done

gate: all voids
	@printf '%s\n' $(patsubst $(BUILD)/%,%,$(ALL)) > $(BUILD)/gate_binlist.txt
	./gate_correctness_full.sh $(BUILD)/gate_binlist.txt results/gates

clean:
	rm -rf $(BUILD)

$(eval $(call RECEM_RULE,p_n16_tm_bat_o1_M_L1_le6_m1_ofcmin,$(BASE) $(N16) $(TM) $(BAT) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1 $(OFCMIN)))
$(eval $(call RECEM_RULE,p_n16_tm_bat_o1_M_L1_le6_m1_ofcmid,$(BASE) $(N16) $(TM) $(BAT) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1 $(OFCMID)))

$(eval $(call RECEM_RULE,p_n8_rg_ser_o1_M_L1_le6_m1,$(BASE) $(N8) $(RG) $(SER) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n8_tm_ser_o2_L1_le6_m1,$(BASE) $(N8) $(TM) $(SER) $(O2) $(LE6) -DRECEM_MINCTA=1))

PK   := -DRECEM_HALO_PACK=1
R4Z9 := -DRECEM_F64=0 -DRECEM_RAD=4 -DRECEM_T=2 -DRECEM_RTX=2 -DRECEM_RTY=4 -DRECEM_RTZ=9 -DRECEM_TMA_DEPTH=9

$(eval $(call RECEM_RULE,p_n12_r3t2_tm_ser_o2_M_L1_m1,$(R3F) $(N12) $(TM) $(SER) $(O2) $(MM) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n12_r3t2_tm_ser_o2_M_L1_m1_pk,$(R3F) $(N12) $(TM) $(SER) $(O2) $(MM) -DRECEM_MINCTA=1 $(PK)))
$(eval $(call RECEM_RULE,p_n12_r4t2_tm_ser_o2_M_L1_m1_pk,$(R4F) $(N12) $(TM) $(SER) $(O2) $(MM) -DRECEM_MINCTA=1 $(PK)))
$(eval $(call RECEM_RULE,p_n12_r4t2z9_rg_ser_o2_M_L1_m1,$(R4Z9) $(N12) $(RG) $(SER) $(O2) $(MM) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p_n16_tm_ser_o1_M_L1_le6_m1_pk_inert,$(BASE) $(N16) $(TM) $(SER) $(O1) $(MM) $(LE6) -DRECEM_MINCTA=1 $(PK)))

$(eval $(call RECEM_VOID,n16_r3t2_tm_seg,$(R3F) $(N16) $(TM) $(SER) $(O2) $(MM) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,n16_r4t2_tm_seg,$(R4F) $(N16) $(TM) $(SER) $(O2) $(MM) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,n16_r4t2_tm_seg_pk,$(R4F) $(N16) $(TM) $(SER) $(O2) $(MM) -DRECEM_MINCTA=1 $(PK)))
$(eval $(call RECEM_RULE,p_n12_r4t2_rg_ser_o2_M_L1_m1_pk,$(R4F) $(N12) $(RG) $(SER) $(O2) $(MM) -DRECEM_MINCTA=1 $(PK)))
$(eval $(call RECEM_RULE,p_n12_r4t2_tm_ser_o2_M_L1_m1_nopack,$(R4F) $(N12) $(TM) $(SER) $(O2) $(MM) -DRECEM_MINCTA=1))

F64   := -DRECEM_F64=1
N4    := -DRECEM_NWARP=4
B1_64 := $(F64) -DRECEM_RAD=1 -DRECEM_RTX=2 -DRECEM_RTY=4 -DRECEM_RTZ=4
R2_64 := $(F64) -DRECEM_RAD=2 -DRECEM_RTX=2 -DRECEM_RTY=4 -DRECEM_RTZ=6
REC   := $(MM) $(LE6) -DRECEM_MINCTA=1

$(eval $(call RECEM_RULE,f64_r1_t2_n4_rg_ser_o2,$(B1_64) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t2_n4_sm_ser_o2,$(B1_64) -DRECEM_T=2 $(N4) $(SM) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t2_n4_tm_ser_o2,$(B1_64) -DRECEM_T=2 $(N4) $(TM) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t2_n8_rg_ser_o2,$(B1_64) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t2_n8_sm_ser_o2,$(B1_64) -DRECEM_T=2 $(N8) $(SM) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t2_n8_tm_ser_o2,$(B1_64) -DRECEM_T=2 $(N8) $(TM) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t2_n12_rg_ser_o2,$(B1_64) -DRECEM_T=2 $(N12) $(RG) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t2_n12_tm_ser_o2,$(B1_64) -DRECEM_T=2 $(N12) $(TM) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t2_n16_rg_ser_o2,$(B1_64) -DRECEM_T=2 $(N16) $(RG) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t2_n16_tm_ser_o2,$(B1_64) -DRECEM_T=2 $(N16) $(TM) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t4_n4_rg_ser_o2,$(B1_64) -DRECEM_T=4 $(N4) $(RG) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t4_n4_tm_ser_o2,$(B1_64) -DRECEM_T=4 $(N4) $(TM) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t4_n8_rg_ser_o2,$(B1_64) -DRECEM_T=4 $(N8) $(RG) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t4_n8_tm_ser_o2,$(B1_64) -DRECEM_T=4 $(N8) $(TM) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t4_n12_rg_ser_o2,$(B1_64) -DRECEM_T=4 $(N12) $(RG) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t4_n12_tm_ser_o2,$(B1_64) -DRECEM_T=4 $(N12) $(TM) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t2_n8_rg_ser_o0,$(B1_64) -DRECEM_T=2 $(N8) $(RG) $(SER) -DRECEM_OPFORM=0 $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t2_n8_tm_ser_o0,$(B1_64) -DRECEM_T=2 $(N8) $(TM) $(SER) -DRECEM_OPFORM=0 $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t2_n8_rg_ser_o1,$(B1_64) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O1) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t2_n8_tm_ser_o1,$(B1_64) -DRECEM_T=2 $(N8) $(TM) $(SER) $(O1) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t4_n8_tm_bat_o2,$(B1_64) -DRECEM_T=4 $(N8) $(TM) $(BAT) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r1_t4_n8_rg_bat_o2,$(B1_64) -DRECEM_T=4 $(N8) $(RG) $(BAT) $(O2) $(REC)))

$(eval $(call RECEM_RULE,f64_r2_t2_n8_rg_ser_o2,$(R2_64) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r2_t2_n8_sm_ser_o2,$(R2_64) -DRECEM_T=2 $(N8) $(SM) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r2_t2_n8_tm_ser_o2,$(R2_64) -DRECEM_T=2 $(N8) $(TM) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r2_t2_n12_rg_ser_o2,$(R2_64) -DRECEM_T=2 $(N12) $(RG) $(SER) $(O2) $(REC)))
$(eval $(call RECEM_RULE,f64_r2_t2_n12_tm_ser_o2,$(R2_64) -DRECEM_T=2 $(N12) $(TM) $(SER) $(O2) $(REC)))

all: $(ALL)
voids: $(VOIDS)
