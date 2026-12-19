# Builds the 2D star stencil kernel:
# test configurations, refused configurations and SASS listings.
# SM_ARCH=100a (GB200) or 103a (B300).
CUDA_HOME ?= $(firstword $(wildcard /shared/software/hpc_sdk/Linux_$(shell uname -m)/26.3/cuda) \
                         $(wildcard /opt/nvidia/hpc_sdk/Linux_$(shell uname -m)/26.3/cuda))
NVCC      := $(CUDA_HOME)/bin/nvcc
CUOBJDUMP := $(CUDA_HOME)/bin/cuobjdump
BUILD     := build

COMMON := -O3 -std=c++17 -Xptxas -v -Xptxas --warn-on-spills -lineinfo --expt-relaxed-constexpr -Xcompiler -fopenmp -Xcompiler -ffp-contract=off

PTXSCOPE := awk 'BEGIN{k=1} /^ptxas warning/{if(/function/ && !/recem_stencil/) next; print; next} /Compiling entry function/{k=/recem_stencil/} k'
SM_ARCH ?= 100a
ARCH_A := -gencode arch=compute_$(SM_ARCH),code=sm_$(SM_ARCH)
LIBS   := -lcuda -lgomp
SRC    := main.cu kernel.cuh Makefile

STRUCTURE_SEAM  := buf_park buf_restore_issue
STRUCTURE_FILES := kernel.cuh

define RECEM_RULE
$(BUILD)/$(1): $(SRC)
	@mkdir -p $(BUILD)
	@echo "$(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o $(BUILD)/$(1) $(LIBS)" >> $(BUILD)/build_cmds.log
	@$(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o $$@ $(LIBS) 2> $(BUILD)/rawptx_$(1).log; rc=$$$$?; \
	 $(PTXSCOPE) $(BUILD)/rawptx_$(1).log > $(BUILD)/ptxas_$(1).log; \
	 if [ $$$$rc != 0 ]; then cat $(BUILD)/rawptx_$(1).log >&2; exit $$$$rc; fi
	@printf "%-56s " "$(1)"; grep -E "Used [0-9]+ registers" $(BUILD)/ptxas_$(1).log | tail -1 || true
	@if grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' $(BUILD)/ptxas_$(1).log; then \
	   b=$$$$(grep -oE '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' $(BUILD)/ptxas_$(1).log | tr '\n' ' '); \
	   printf "*** SPILL: %s %s-- RECORDED, NOT QUOTABLE (the audit and the campaign engine refuse it; the build does not)\n" "$(1)" "$$$$b"; fi
ALL += $(BUILD)/$(1)
endef
define RECEM_VOID
$(BUILD)/void_$(1).log: $(SRC)
	@mkdir -p $(BUILD)
	-@$(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o /dev/null $(LIBS) > $$@ 2>&1; \
	  printf "%-40s " "VOID-probe $(1)"; \
	  m=$$$$(tr '\n' ' ' < $$@ | grep -oE 'static assertion failed with "[^"]*"' | head -1); \
	  if [ -z "$$$$m" ]; then m=$$$$(grep -oE '#error[^\n]*' $$@ | head -1); fi; \
	  if [ -z "$$$$m" ]; then m="*** (compiled OK - NOT A VOID CELL: the refusal this probe asserts does not exist)"; fi; \
	  echo "$$$$m" | cut -c1-150
VOIDS += $(BUILD)/void_$(1).log
endef

define RECEM_VOIDR
$(BUILD)/voidr_$(1): $(SRC)
	@mkdir -p $(BUILD)
	@echo "$(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o $(BUILD)/voidr_$(1) $(LIBS)" >> $(BUILD)/build_cmds.log
	@$(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o $$@ $(LIBS) 2> $(BUILD)/rawptx_voidr_$(1).log; rc=$$$$?; \
	 $(PTXSCOPE) $(BUILD)/rawptx_voidr_$(1).log > $(BUILD)/ptxas_voidr_$(1).log; \
	 if [ $$$$rc != 0 ]; then cat $(BUILD)/rawptx_voidr_$(1).log >&2; \
	   printf "%-40s *** FAIL: the VOID-R configuration did not build\n" "VOID-R $(1)"; exit $$$$rc; fi
	@printf "%-40s recorded: " "VOID-R $(1)"
	@grep -oE 'Used [0-9]+ registers' $(BUILD)/ptxas_voidr_$(1).log | tail -1 | tr -d '\n'
	@printf " | "
	@grep -oE '[0-9]+ bytes stack frame, [0-9]+ bytes spill stores, [0-9]+ bytes spill loads' \
	   $(BUILD)/ptxas_voidr_$(1).log | tail -1 | tr -d '\n'
	@grep -qE '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' $(BUILD)/ptxas_voidr_$(1).log \
	  || printf "  *** NO LONGER SPILLS: this record has lost its ground and must be re-reviewed"
	@echo
VOIDRS += $(BUILD)/voidr_$(1)
endef

F32 := -DRECEM_F64=0
F64 := -DRECEM_F64=1
R1  := $(F32) -DRECEM_RAD=1
R2  := $(F32) -DRECEM_RAD=2      
RG  := -DRECEM_BUF=2
SM  := -DRECEM_BUF=1
TM  := -DRECEM_BUF=0
SER := -DRECEM_SCHED=0
BAT := -DRECEM_SCHED=1
SERX:= -DRECEM_SCHED=2
FUL := -DRECEM_SCHED=3
HPF := -DRECEM_SCHED=4
O0  := -DRECEM_OPFORM=0
O1  := -DRECEM_OPFORM=1
O2  := -DRECEM_OPFORM=2
UU  := -DRECEM_PIPELINE_UNROLL=0
RR  := -DRECEM_TEMPORAL_UNROLL=0
W0  := -DRECEM_WARP_HALO=0     
N1  := -DRECEM_NWARP=1
N4  := -DRECEM_NWARP=4
N8  := -DRECEM_NWARP=8
N16 := -DRECEM_NWARP=16
X4  := -DRECEM_RTX=4
X8  := -DRECEM_RTX=8
Y4  := -DRECEM_RTY=4
Y8  := -DRECEM_RTY=8
CTL := -DRECEM_ALLOW_TEST_CONTROL=1

BASE := $(R1) $(X8) $(Y8) -DRECEM_T=2
$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_rg_ser_o0_L0_m2,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))

$(eval $(call RECEM_RULE,p5_n4_x8y8_t3_rg_ser_o0_L0_m2,$(R1) $(X8) $(Y8) -DRECEM_T=3 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t5_rg_ser_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=5 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t7_rg_ser_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=7 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t8_rg_ser_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=8 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_sm_ser_o0_L0_m2,$(BASE) $(N4) $(SM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t3_sm_ser_o0_L0_m2,$(R1) $(X8) $(Y8) -DRECEM_T=3 $(N4) $(SM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t5_sm_ser_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=5 $(N4) $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t8_sm_ser_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=8 $(N4) $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_tm_ser_o0_L0_m2,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t3_tm_ser_o0_L0_m2,$(R1) $(X8) $(Y8) -DRECEM_T=3 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t5_tm_ser_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=5 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t8_tm_ser_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=8 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p5_n4_x4y4_t6_tm_ser_o0_L0_m2,$(R1) $(X4) $(Y4) -DRECEM_T=6 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n4_x4y4_t8_rg_ser_o0_S512_L0_m2,$(R1) $(X4) $(Y4) -DRECEM_T=8 $(N4) $(RG) $(SER) $(O0) -DRECEM_YSEG=512 -DRECEM_MINCTA=2))

REFGEO := $(R1) -DRECEM_T=12 $(X8) -DRECEM_RTY=3 $(O2) -DRECEM_YSEG=252 $(SER) $(UU) -DRECEM_MINCTA=2
$(eval $(call RECEM_RULE,p5_n1_x8y3_t12_rg_ser_o2_U_S252_L0_m2,$(REFGEO) $(N1) $(RG)))
$(eval $(call RECEM_RULE,p5_n4_x8y3_t12_tm_ser_o2_U_S252_L0_m2,$(REFGEO) $(N4) $(TM)))
$(eval $(call RECEM_RULE,p5_n1_x8y3_t12_tm_ser_o2_U_D4_S252_L0_m2,$(REFGEO) $(N1) $(TM) -DRECEM_PARK_TIERS=4))

$(eval $(call RECEM_RULE,p5_n4_x4y6_t10_tm_ser_o2_S252_L0_m1,$(R1) $(X4) -DRECEM_RTY=6 -DRECEM_T=10 $(N4) $(TM) $(SER) $(O2) -DRECEM_YSEG=252 -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x4y6_t10_tm_ser_o2_I1_S252_L0_m1,$(R1) $(X4) -DRECEM_RTY=6 -DRECEM_T=10 $(N4) $(TM) $(SER) $(O2) -DRECEM_YSEG=252 -DRECEM_PARK_INTERLEAVE=1 -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x4y6_t12_tm_ser_o2_S252_L0_m1,$(R1) $(X4) -DRECEM_RTY=6 -DRECEM_T=12 $(N4) $(TM) $(SER) $(O2) -DRECEM_YSEG=252 -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x4y6_t12_tm_ser_o2_I1_S252_L0_m1,$(R1) $(X4) -DRECEM_RTY=6 -DRECEM_T=12 $(N4) $(TM) $(SER) $(O2) -DRECEM_YSEG=252 -DRECEM_PARK_INTERLEAVE=1 -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p5_n4_x4y4_t12_rg_ser_o0_L0_m1,$(R1) $(X4) $(Y4) -DRECEM_T=12 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x4y4_t12_tm_ser_o0_L0_m1,$(R1) $(X4) $(Y4) -DRECEM_T=12 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x4y4_t16_tm_ser_o0_L0_m1,$(R1) $(X4) $(Y4) -DRECEM_T=16 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p5_n4_x8y8_t12_tm_ser_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=12 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t12_tm_ser_o0_D8_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=12 $(N4) $(TM) $(SER) $(O0) -DRECEM_PARK_TIERS=8 -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t5_tm_ser_o0_D2_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=5 $(N4) $(TM) $(SER) $(O0) -DRECEM_PARK_TIERS=2 -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p5_n4_x4y8_t2_rg_ser_o0_L0_m2,$(R1) $(X4) $(Y8) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n4_x8y4_t2_rg_ser_o0_L0_m2,$(R1) $(X8) $(Y4) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n8_x8y8_t2_rg_ser_o0_L0_m1,$(BASE) $(N8) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n1_x8y8_t5_rg_ser_o0_L0_m8,$(R1) $(X8) $(Y8) -DRECEM_T=5 $(N1) $(RG) $(SER) $(O0) -DRECEM_MINCTA=8))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_rg_ser_o0_U_L0_m2,$(BASE) $(N4) $(RG) $(SER) $(O0) $(UU) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t5_rg_ser_o0_U_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=5 $(N4) $(RG) $(SER) $(O0) $(UU) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_sm_ser_o0_R_L0_m2,$(BASE) $(N4) $(SM) $(SER) $(O0) $(RR) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_tm_ser_o0_R_L0_m2,$(BASE) $(N4) $(TM) $(SER) $(O0) $(RR) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_rg_ser_o0_L1_m2,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))

$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_rg_ser_o1_L0_m2,$(BASE) $(N4) $(RG) $(SER) $(O1) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_rg_ser_o2_L0_m2,$(BASE) $(N4) $(RG) $(SER) $(O2) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t5_tm_ser_o2_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=5 $(N4) $(TM) $(SER) $(O2) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_rg_ser_o0_W0_L0_m2,$(BASE) $(N4) $(RG) $(SER) $(O0) $(W0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t5_rg_ser_o0_W0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=5 $(N4) $(RG) $(SER) $(O0) $(W0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_tm_ser_o0_W0_L0_m2,$(BASE) $(N4) $(TM) $(SER) $(O0) $(W0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t5_tm_ser_o0_W0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=5 $(N4) $(TM) $(SER) $(O0) $(W0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p5_n4_x8y8_t5_tm_bat_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=5 $(N4) $(TM) $(BAT) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t5_tm_serx_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=5 $(N4) $(TM) $(SERX) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_tm_ful_o0_L0_m2,$(BASE) $(N4) $(TM) $(FUL) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_tm_hpf_o0_L0_m2,$(BASE) $(N4) $(TM) $(HPF) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t5_sm_bat_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=5 $(N4) $(SM) $(BAT) $(O0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_rg_ser_o0_L0_m1_rad2,$(R2) $(X8) $(Y8) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_tm_ser_o0_L0_m1_rad2,$(R2) $(X8) $(Y8) -DRECEM_T=2 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))

X4Y3 := $(X4) -DRECEM_RTY=3
REF64 := $(F64) -DRECEM_RAD=1 $(N1) -DRECEM_RTY=3 $(O2) -DRECEM_YSEG=252 $(SER) $(UU) -DRECEM_MINCTA=2
$(eval $(call RECEM_RULE,p5_n1_x8y3_t4_rg_ser_o2_U_S252_L0_m2_f64,$(REF64) $(X8) -DRECEM_T=4 $(RG)))
$(eval $(call RECEM_VOIDR,n1_x8y3_t6_rg_ser_o2_U_S252_L0_m2_f64_war_spill,$(REF64) $(X8) -DRECEM_T=6 $(RG)))
$(eval $(call RECEM_RULE,p5_n1_x8y3_t6_tm_ser_o2_U_D4_S252_L0_m2_f64,$(REF64) $(X8) -DRECEM_T=6 $(TM) -DRECEM_PARK_TIERS=4))
$(eval $(call RECEM_RULE,p5_n1_x8y3_t4_tm_ser_o2_U_S252_L0_m2_f64,$(REF64) $(X8) -DRECEM_T=4 $(TM)))
$(eval $(call RECEM_RULE,p5_n1_x8y3_t6_tm_ser_o2_U_S252_L0_m2_f64,$(REF64) $(X8) -DRECEM_T=6 $(TM)))
$(eval $(call RECEM_RULE,p5_n1_x8y3_t8_tm_ser_o2_U_S252_L0_m2_f64,$(REF64) $(X8) -DRECEM_T=8 $(TM)))
$(eval $(call RECEM_RULE,p5_n1_x8y3_t10_tm_ser_o2_U_S252_L0_m2_f64,$(REF64) $(X8) -DRECEM_T=10 $(TM)))
$(eval $(call RECEM_RULE,p5_n1_x8y3_t12_tm_ser_o2_U_S252_L0_m2_f64,$(REF64) $(X8) -DRECEM_T=12 $(TM)))
$(eval $(call RECEM_RULE,p5_n1_x4y3_t12_tm_ser_o2_U_S252_L0_m2_f64,$(REF64) $(X4) -DRECEM_T=12 $(TM)))
$(eval $(call RECEM_RULE,p5_n1_x4y3_t16_tm_ser_o2_U_S252_L0_m2_f64,$(REF64) $(X4) -DRECEM_T=16 $(TM)))
B64 := $(F64) -DRECEM_RAD=1 $(X8) $(Y8) $(N4) $(SER) $(O0) -DRECEM_MINCTA=2
$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_rg_ser_o0_L0_m2_f64,$(B64) -DRECEM_T=2 $(RG)))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t3_rg_ser_o0_L0_m2_f64,$(B64) -DRECEM_T=3 $(RG)))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_sm_ser_o0_L0_m2_f64,$(B64) -DRECEM_T=2 $(SM)))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t3_sm_ser_o0_L0_m2_f64,$(B64) -DRECEM_T=3 $(SM)))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t2_rg_ser_o0_L0_m1_f64,$(F64) -DRECEM_RAD=1 $(X8) $(Y8) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))

CBASE3   := $(R1) $(X8) $(Y8) -DRECEM_T=3 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2
CBASE3SM := $(R1) $(X8) $(Y8) -DRECEM_T=3 $(N4) $(SM) $(SER) $(O0) -DRECEM_MINCTA=2
CBASE3TM := $(R1) $(X8) $(Y8) -DRECEM_T=3 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2
$(eval $(call RECEM_RULE,p5_n4_x8y8_t3_rg_ser_o0_W0_L0_m2_RINGPOISON,$(CBASE3) $(W0) -DRECEM_RING_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t3_rg_ser_o0_W0_L0_m2_SEAMPOISON,$(CBASE3) $(W0) -DRECEM_SEAM_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t3_rg_ser_o0_L0_m2_BUFPOISON,$(CBASE3) -DRECEM_BUF_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t3_sm_ser_o0_L0_m2_BUFPOISON,$(CBASE3SM) -DRECEM_BUF_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t3_sm_ser_o0_L0_m2_PARKALIAS,$(CBASE3SM) -DRECEM_PARK_ALIAS=1 $(CTL)))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t3_tm_ser_o0_L0_m2_BUFPOISON,$(CBASE3TM) -DRECEM_BUF_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t3_tm_bat_o0_L0_m2_BUFPOISON,$(R1) $(X8) $(Y8) -DRECEM_T=3 $(N4) $(TM) $(BAT) $(O0) -DRECEM_MINCTA=2 -DRECEM_BUF_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p5_n4_x8y8_t3_rg_ser_o0_L0_m2_OVLWIDE,$(CBASE3) -DRECEM_OVL_WIDEMASK=1 $(CTL)))

$(eval $(call RECEM_VOID,sched_out_of_range,$(BASE) $(N4) $(RG) -DRECEM_SCHED=7 $(O0)))
$(eval $(call RECEM_VOID,opform_reserved,$(BASE) $(N4) $(RG) $(SER) -DRECEM_OPFORM=4))
$(eval $(call RECEM_VOID,rolltier_on_reg,$(BASE) $(N4) $(RG) $(SER) $(O0) $(RR)))
$(eval $(call RECEM_VOID,parkalias_on_reg,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_PARK_ALIAS=1 $(CTL)))
$(eval $(call RECEM_VOID,ovl_ringpoison_vacuous,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_RING_POISON=1 $(CTL)))
$(eval $(call RECEM_VOID,poison_unauthorized,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_BUF_POISON=1))
$(eval $(call RECEM_VOID,nwarp_two,$(BASE) -DRECEM_NWARP=2 $(RG) $(SER) $(O0)))
$(eval $(call RECEM_VOID,tmem_capacity_n16_t16,$(R1) $(X8) $(Y8) -DRECEM_T=16 $(N16) $(TM) $(SER) $(O0)))
$(eval $(call RECEM_RULE,p5_n8_x8y8_t9_tm_ser_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=9 $(N8) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_VOID,parktiers_on_reg,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_PARK_TIERS=1))
$(eval $(call RECEM_VOID,parktiers_zero_on_reg,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_PARK_TIERS=0))
$(eval $(call RECEM_VOID,interleave_on_reg,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_PARK_INTERLEAVE=1))
$(eval $(call RECEM_VOID,interleave_with_partial_park,$(R1) $(X8) $(Y8) -DRECEM_T=12 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1 -DRECEM_PARK_TIERS=4 -DRECEM_PARK_INTERLEAVE=1))
$(eval $(call RECEM_VOID,interleave_rolled_tier,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_PARK_INTERLEAVE=1 -DRECEM_TEMPORAL_UNROLL=0))
$(eval $(call RECEM_VOID,parktiers_above_t,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_PARK_TIERS=3))
$(eval $(call RECEM_VOID,parktiers_negative,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_PARK_TIERS=-1))
$(eval $(call RECEM_VOID,yseg_not_whole_visits,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_YSEG=100))
$(eval $(call RECEM_VOID,spelling_rtz,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_RTZ=4))
$(eval $(call RECEM_VOID,spelling_zseg,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_ZSEG=128))
$(eval $(call RECEM_VOID,spelling_lead,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_LEAD=10))
$(eval $(call RECEM_VOID,spelling_ring_law,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_RING_LAW=0))
$(eval $(call RECEM_VOID,spelling_merge_y,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_MERGE_Y=1))
$(eval $(call RECEM_VOID,spelling_roll_tier,$(BASE) $(N4) $(SM) $(SER) $(O0) -DRECEM_ROLL_TIER=1))
$(eval $(call RECEM_VOID,spelling_tm_layer,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_TM_LAYER=1))
$(eval $(call RECEM_VOID,spelling_tm_dose,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_TM_DOSE=0))
$(eval $(call RECEM_VOID,spelling_tm_dose_partial,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_TM_DOSE=3))
$(eval $(call RECEM_VOID,spelling_tm_join,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_TM_JOIN=1))
$(eval $(call RECEM_VOID,deleted_st_join_zero,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_ST_JOIN=0))
$(eval $(call RECEM_VOID,deleted_st_join_sink,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_ST_JOIN=1))
$(eval $(call RECEM_VOID,cascade_exec,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_EXEC=1))
$(eval $(call RECEM_VOID,cascade_casc_park,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_CASC_PARK=2))
$(eval $(call RECEM_VOID,cascade_casc_slab,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_CASC_SLAB=6))
$(eval $(call RECEM_VOID,cascade_casc_spread,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_CASC_SPREAD=3))
$(eval $(call RECEM_VOID,cascade_tiley,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_TILEY=2))
$(eval $(call RECEM_VOID,cascade_park_form,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_PARK_FORM=1))
$(eval $(call RECEM_VOID,cascade_park_batch,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_PARK_BATCH=2))
$(eval $(call RECEM_VOID,cascade_park_sched,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_PARK_SCHED=1))
$(eval $(call RECEM_VOID,cascade_park_pad,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_PARK_PAD=1))
$(eval $(call RECEM_VOID,cascade_claim_form,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_CLAIM_FORM=1))
$(eval $(call RECEM_VOID,cascade_allow_underclaim,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_ALLOW_UNDERCLAIM=1))
$(eval $(call RECEM_VOID,cascade_xcomm,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_XCOMM=1))

.PHONY: all voids voidrs base champions gate audit sass clean regs all-list
all: $(ALL)
voids: $(VOIDS) $(VOIDRS)
voidrs: $(VOIDRS)
base: $(BUILD)/p5_n4_x8y8_t2_rg_ser_o0_L0_m2
CHAMP_REG  := $(BUILD)/p5_n1_x8y3_t12_rg_ser_o2_U_S252_L0_m2
CHAMP_TMEM := $(BUILD)/p5_n4_x8y3_t12_tm_ser_o2_U_S252_L0_m2
champions: $(CHAMP_REG) $(CHAMP_TMEM)

ALL_BINS := $(patsubst $(BUILD)/%,%,$(ALL))
all-list:
	@printf '%s\n' $(ALL_BINS)

SASS_BINS ?= $(ALL_BINS)
sass:
	@for b in $(SASS_BINS); do \
	  if [ -x $(BUILD)/$$b ]; then $(CUOBJDUMP) -sass $(BUILD)/$$b > $(BUILD)/$$b.sass; fi; done; echo "sass done"

regs:
	@for f in $(BUILD)/ptxas_*.log; do printf "%-56s " "$$(basename $$f .log | sed s/ptxas_//)"; \
	  grep -oE "Used [0-9]+ registers" $$f | tail -1 | tr -d '\n'; \
	  s=$$(grep -oE "[1-9][0-9]* bytes (stack frame|spill stores|spill loads)" $$f | tr '\n' ' '); \
	  if [ -n "$$s" ]; then printf "  SPILL %s" "$$s"; else printf "  spills=0"; fi; echo; done

audit: $(ALL)
	@./gate_effective_sass.sh $(ALL_BINS)

gate:
	./gate_correctness_full.sh

clean:
	rm -rf $(BUILD)
