# Builds the 2D box stencil kernel:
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

define RECEM_RULE
$(BUILD)/$(1): $(SRC)
	@mkdir -p $(BUILD)
	@echo "$(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o $(BUILD)/$(1) $(LIBS)" >> $(BUILD)/build_cmds.log
	@$(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o $$@ $(LIBS) 2> $(BUILD)/rawptx_$(1).log; rc=$$$$?; \
	 $(PTXSCOPE) $(BUILD)/rawptx_$(1).log > $(BUILD)/ptxas_$(1).log; \
	 if [ $$$$rc != 0 ]; then cat $(BUILD)/rawptx_$(1).log >&2; exit $$$$rc; fi
	@printf "%-52s " "$(1)"; grep -E "Used [0-9]+ registers" $(BUILD)/ptxas_$(1).log | tail -1 || true
	@if grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' $(BUILD)/ptxas_$(1).log; then \
	   b=$$$$(grep -oE '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' $(BUILD)/ptxas_$(1).log | tr '\n' ' '); \
	   printf "*** SPILL: %s %s-- RECORDED, NOT QUOTABLE (the audit and the campaign engine refuse it; the build does not)\n" "$(1)" "$$$$b"; fi
ALL += $(BUILD)/$(1)
endef
define RECEM_VOID
$(BUILD)/void_$(1).log: $(SRC)
	@mkdir -p $(BUILD)
	-@$(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o /dev/null $(LIBS) > $$@ 2>&1; \
	  printf "%-52s " "VOID-probe $(1)"; \
	  m=$$$$(tr '\n' ' ' < $$@ | grep -oE 'static assertion failed with "[^"]*"' | head -1); \
	  if [ -z "$$$$m" ]; then m=$$$$(grep -oE '#error[^\n]*' $$@ | head -1); fi; \
	  if [ -z "$$$$m" ]; then m="*** (compiled OK - NOT A VOID CELL: the refusal this probe asserts does not exist)"; fi; \
	  echo "$$$$m" | cut -c1-150
VOIDS += $(BUILD)/void_$(1).log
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
FUL := -DRECEM_SCHED=3           
O0  := -DRECEM_OPFORM=0
O4  := -DRECEM_OPFORM=4      
MM  := -DRECEM_PIPELINE_UNROLL=0
N4  := -DRECEM_NWARP=4
N8  := -DRECEM_NWARP=8
N12 := -DRECEM_NWARP=12
N16 := -DRECEM_NWARP=16
X2  := -DRECEM_RTX=2
X4  := -DRECEM_RTX=4
X8  := -DRECEM_RTX=8
Y4  := -DRECEM_RTY=4
Y8  := -DRECEM_RTY=8
CTL := -DRECEM_ALLOW_TEST_CONTROL=1
X6  := -DRECEM_RTX=6
Y1  := -DRECEM_RTY=1
Y2  := -DRECEM_RTY=2

BASE := $(R1) $(X8) $(Y8) -DRECEM_T=2
$(eval $(call RECEM_RULE,p9_n4_x8y8_t2_rg_ser_o0_L0_m2,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))

$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_rg_ser_o0_L0_m2,$(R1) $(X8) $(Y8) -DRECEM_T=3 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t5_rg_ser_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=5 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t8_rg_ser_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=8 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p9_n4_x8y8_t2_rg_ser_o0_M_L0_m2,$(BASE) $(N4) $(RG) $(SER) $(O0) $(MM) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t8_rg_ser_o0_M_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=8 $(N4) $(RG) $(SER) $(O0) $(MM) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p9_n4_x4y8_t2_rg_ser_o0_L0_m2,$(R1) $(X4) $(Y8) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p9_n4_x8y4_t2_rg_ser_o0_L0_m2,$(R1) $(X8) $(Y4) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p9_n4_x4y4_t2_rg_ser_o0_L0_m2,$(R1) $(X4) $(Y4) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p9_n8_x8y8_t2_rg_ser_o0_L0_m1,$(BASE) $(N8) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n8_x4y8_t2_rg_ser_o0_L0_m1,$(R1) $(X4) $(Y8) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y4_t8_rg_ser_o0_L0_m1,$(R1) $(X8) $(Y4) -DRECEM_T=8 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p9_n4_x8y8_t2_rg_ser_o0_L1_m2,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2))

$(eval $(call RECEM_RULE,p9_n4_x8y8_t2_rg_ser_o4_L0_m2,$(BASE) $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_rg_ser_o4_L0_m2,$(R1) $(X8) $(Y8) -DRECEM_T=3 $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t5_rg_ser_o4_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=5 $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t8_rg_ser_o4_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=8 $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t2_rg_ser_o4_M_L0_m2,$(BASE) $(N4) $(RG) $(SER) $(O4) $(MM) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t8_rg_ser_o4_M_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=8 $(N4) $(RG) $(SER) $(O4) $(MM) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x4y8_t2_rg_ser_o4_L0_m2,$(R1) $(X4) $(Y8) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p9_n4_x8y4_t2_rg_ser_o4_L0_m2,$(R1) $(X8) $(Y4) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p9_n4_x4y4_t2_rg_ser_o4_L0_m2,$(R1) $(X4) $(Y4) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p9_n8_x8y8_t2_rg_ser_o4_L0_m1,$(BASE) $(N8) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n8_x4y8_t2_rg_ser_o4_L0_m1,$(R1) $(X4) $(Y8) -DRECEM_T=2 $(N8) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y4_t8_rg_ser_o4_L0_m1,$(R1) $(X8) $(Y4) -DRECEM_T=8 $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t2_rg_ser_o4_L1_m2,$(BASE) $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=2))

$(eval $(call RECEM_RULE,p9_n4_x8y8_t2_sm_ser_o0_L0_m2,$(BASE) $(N4) $(SM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_sm_ser_o0_L0_m2,$(R1) $(X8) $(Y8) -DRECEM_T=3 $(N4) $(SM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t5_sm_ser_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=5 $(N4) $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t8_sm_ser_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=8 $(N4) $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t2_tm_ser_o0_L0_m2,$(BASE) $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_tm_ser_o0_L0_m2,$(R1) $(X8) $(Y8) -DRECEM_T=3 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t5_tm_ser_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=5 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t8_tm_ser_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=8 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t8_sm_ser_o4_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=8 $(N4) $(SM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t8_tm_ser_o4_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=8 $(N4) $(TM) $(SER) $(O4) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t8_rg_bat_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=8 $(N4) $(RG) $(BAT) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t8_sm_bat_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=8 $(N4) $(SM) $(BAT) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t8_tm_bat_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=8 $(N4) $(TM) $(BAT) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t2_rg_ful_o0_L0_m2,$(BASE) $(N4) $(RG) $(FUL) $(O0) -DRECEM_MINCTA=2))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t8_tm_ful_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=8 $(N4) $(TM) $(FUL) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t8_sm_bat_o0_R_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=8 $(N4) $(SM) $(BAT) $(O0) -DRECEM_TEMPORAL_UNROLL=0 -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t2_rg_ser_o0_L0_m1_rad2,$(R2) $(X8) $(Y8) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t2_sm_ser_o0_L0_m1_rad2,$(R2) $(X8) $(Y8) -DRECEM_T=2 $(N4) $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t2_tm_ser_o0_L0_m1_rad2,$(R2) $(X8) $(Y8) -DRECEM_T=2 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=1))

$(eval $(call RECEM_RULE,p9_n4_x8y8_t2_rg_ser_o0_L0_m1_f64,$(F64) -DRECEM_RAD=1 $(X8) $(Y8) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=1))

CBASE3 := $(R1) $(X8) $(Y8) -DRECEM_T=3 $(N4) $(RG) $(SER) $(O0) -DRECEM_MINCTA=2
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_rg_ser_o0_L0_m2_RINGPOISON,$(CBASE3) -DRECEM_RING_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_rg_ser_o0_L0_m2_SEAMPOISON,$(CBASE3) -DRECEM_SEAM_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_rg_ser_o0_L0_m2_BUFPOISON,$(CBASE3) -DRECEM_BUF_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_rg_ser_o0_L0_m2_RAMPSTAR,$(CBASE3) -DRECEM_RAMP_STAR=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_rg_ser_o0_L0_m2_ORIGINSTAR,$(CBASE3) -DRECEM_ORIGIN_STAR=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_rg_ser_o0_L0_m2_STARFORK,$(CBASE3) -DRECEM_ORIGIN_STAR=1 -DRECEM_RAMP_STAR=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_rg_ser_o0_L0_m2_CQPOISON,$(CBASE3) -DRECEM_CQ_POISON=1 $(CTL)))
CBASE3O4 := $(R1) $(X8) $(Y8) -DRECEM_T=3 $(N4) $(RG) $(SER) $(O4) -DRECEM_MINCTA=2
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_rg_ser_o4_L0_m2_RINGPOISON,$(CBASE3O4) -DRECEM_RING_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_rg_ser_o4_L0_m2_SEAMPOISON,$(CBASE3O4) -DRECEM_SEAM_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_rg_ser_o4_L0_m2_BUFPOISON,$(CBASE3O4) -DRECEM_BUF_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_rg_ser_o4_L0_m2_CQPOISON,$(CBASE3O4) -DRECEM_CQ_POISON=1 $(CTL)))

CBASE3SM := $(R1) $(X8) $(Y8) -DRECEM_T=3 $(N4) $(SM) $(SER) $(O0) -DRECEM_MINCTA=2
CBASE3TM := $(R1) $(X8) $(Y8) -DRECEM_T=3 $(N4) $(TM) $(SER) $(O0) -DRECEM_MINCTA=2
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_sm_ser_o0_L0_m2_BUFPOISON,$(CBASE3SM) -DRECEM_BUF_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_sm_ser_o0_L0_m2_RINGPOISON,$(CBASE3SM) -DRECEM_RING_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_sm_ser_o0_L0_m2_SEAMPOISON,$(CBASE3SM) -DRECEM_SEAM_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_sm_ser_o0_L0_m2_CQPOISON,$(CBASE3SM) -DRECEM_CQ_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_sm_ser_o0_L0_m2_PARKALIAS,$(CBASE3SM) -DRECEM_PARK_ALIAS=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_tm_ser_o0_L0_m2_BUFPOISON,$(CBASE3TM) -DRECEM_BUF_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_tm_ser_o0_L0_m2_RINGPOISON,$(CBASE3TM) -DRECEM_RING_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_tm_ser_o0_L0_m2_SEAMPOISON,$(CBASE3TM) -DRECEM_SEAM_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_tm_ser_o0_L0_m2_CQPOISON,$(CBASE3TM) -DRECEM_CQ_POISON=1 $(CTL)))
$(eval $(call RECEM_RULE,p9_n4_x8y8_t3_tm_bat_o0_L0_m2_BUFPOISON,$(R1) $(X8) $(Y8) -DRECEM_T=3 $(N4) $(TM) $(BAT) $(O0) -DRECEM_MINCTA=2 -DRECEM_BUF_POISON=1 $(CTL)))

$(eval $(call RECEM_VOID,sched_reserved,$(BASE) $(N4) $(RG) -DRECEM_SCHED=7 $(O0)))
$(eval $(call RECEM_VOID,ful_rolltier,$(BASE) $(N4) $(SM) $(FUL) $(O0) -DRECEM_TEMPORAL_UNROLL=0))
$(eval $(call RECEM_VOID,parkalias_on_reg,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_PARK_ALIAS=1 $(CTL)))
$(eval $(call RECEM_VOID,rolltier_on_reg,$(BASE) $(N4) $(RG) $(SER) $(O0) -DRECEM_TEMPORAL_UNROLL=0))
$(eval $(call RECEM_VOID,tmem_headroom_n8_t9,$(R1) $(X8) $(Y8) -DRECEM_T=9 $(N8) $(TM) $(SER) $(O0)))
$(eval $(call RECEM_VOID,tmem_capacity_n16_t16,$(R1) $(X8) $(Y8) -DRECEM_T=16 $(N16) $(TM) $(SER) $(O0)))
$(eval $(call RECEM_VOID,opform_reserved,$(BASE) $(N4) $(RG) $(SER) -DRECEM_OPFORM=1))
$(eval $(call RECEM_VOID,opform_o4_f64,$(F64) -DRECEM_RAD=1 $(X8) $(Y8) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O4)))
$(eval $(call RECEM_VOID,opform_o4_oddrtx,$(R1) -DRECEM_RTX=3 $(Y8) -DRECEM_T=2 $(N4) $(RG) $(SER) $(O4)))

$(eval $(call RECEM_RULE,s9_n16_x8y8_t2_sm_ser_o0_L0_m1,$(R1) $(X8) $(Y8) -DRECEM_T=2 $(N16) $(SM) $(SER) $(O0) -DRECEM_MINCTA=1))
RTVOID := $(BUILD)/s9_n16_x8y8_t2_sm_ser_o0_L0_m1
ALL := $(filter-out $(RTVOID),$(ALL))

define RECEM_PERF
$(BUILD)/$(1): $(SRC)
	@mkdir -p $(BUILD)
	@echo "$(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o $(BUILD)/$(1) $(LIBS)" >> $(BUILD)/build_cmds.log
	@rm -f $$@; $(NVCC) $(COMMON) $(ARCH_A) $(2) main.cu -o $$@ $(LIBS) 2> $(BUILD)/rawptx_$(1).log; rc=$$$$?; \
	 $(PTXSCOPE) $(BUILD)/rawptx_$(1).log > $(BUILD)/ptxas_$(1).log; \
	 if [ $$$$rc != 0 ]; then cat $(BUILD)/rawptx_$(1).log >&2; exit $$$$rc; fi
	@printf "%-56s " "$(1)"; grep -oE "Used [0-9]+ registers" $(BUILD)/ptxas_$(1).log | tail -1 | tr -d '\n'; \
	 s=$$$$(grep -oE "[1-9][0-9]* bytes (stack frame|spill stores|spill loads)" $(BUILD)/ptxas_$(1).log | tr '\n' ' '); \
	 if [ -n "$$$$s" ]; then printf "   *** SPILL %s -- NOT A TIMED CELL" "$$$$s"; fi; echo
PERF += $(BUILD)/$(1)
endef
PERF_COMMON := $(R1) $(SER) -DRECEM_MINCTA=1 $(N4)

$(eval $(call RECEM_PERF,b9_n4_x6y2_t5_tm_ser_o0_M_S192_L0_m1,$(PERF_COMMON) $(TM) $(O0) $(MM) $(X6) $(Y2) -DRECEM_T=5 -DRECEM_YSEG=192))
$(eval $(call RECEM_PERF,b9_n4_x6y1_t6_rg_ser_o4_M_S384_L0_m1,$(PERF_COMMON) $(RG) $(O4) $(MM) $(X6) $(Y1) -DRECEM_T=6 -DRECEM_YSEG=384))
$(eval $(call RECEM_PERF,b9_n4_x6y1_t6_rg_ser_o4_M_S192_L0_m1,$(PERF_COMMON) $(RG) $(O4) $(MM) $(X6) $(Y1) -DRECEM_T=6 -DRECEM_YSEG=192))
$(eval $(call RECEM_PERF,b9_n4_x6y2_t5_tm_ser_o0_M_S128_L0_m1,$(PERF_COMMON) $(TM) $(O0) $(MM) $(X6) $(Y2) -DRECEM_T=5 -DRECEM_YSEG=128))
$(eval $(call RECEM_PERF,b9_n4_x6y2_t5_rg_ser_o0_M_S128_L0_m1,$(PERF_COMMON) $(RG) $(O0) $(MM) $(X6) $(Y2) -DRECEM_T=5 -DRECEM_YSEG=128))
$(eval $(call RECEM_PERF,b9_n4_x6y2_t5_rg_ser_o0_M_S192_L0_m1,$(PERF_COMMON) $(RG) $(O0) $(MM) $(X6) $(Y2) -DRECEM_T=5 -DRECEM_YSEG=192))
$(foreach t,2 3 5 8,\
  $(eval $(call RECEM_PERF,b9_n4_x6y2_t$(t)_rg_ser_o0_L0_m1,$(PERF_COMMON) $(RG) $(O0) $(X6) $(Y2) -DRECEM_T=$(t))))
$(foreach t,2 3 5 8,\
  $(eval $(call RECEM_PERF,b9_n4_x6y2_t$(t)_tm_ser_o0_L0_m1,$(PERF_COMMON) $(TM) $(O0) $(X6) $(Y2) -DRECEM_T=$(t))))
$(eval $(call RECEM_PERF,b9_n4_x6y1_t10_rg_ser_o0_L0_m1,$(PERF_COMMON) $(RG) $(O0) $(X6) $(Y1) -DRECEM_T=10))
$(eval $(call RECEM_PERF,b9_n4_x6y1_t10_tm_ser_o0_L0_m1,$(PERF_COMMON) $(TM) $(O0) $(X6) $(Y1) -DRECEM_T=10))

.PHONY: all perf champions voids rtvoid base gate audit sass clean regs all-list perf-list rtvoid-list
all: $(ALL)
perf: $(PERF)
rtvoid: $(RTVOID)
voids: $(VOIDS)
base: $(BUILD)/p9_n4_x8y8_t2_rg_ser_o0_L0_m2
CHAMP_STD := $(BUILD)/b9_n4_x6y2_t5_tm_ser_o0_M_S192_L0_m1
CHAMP_EW  := $(BUILD)/b9_n4_x6y1_t6_rg_ser_o4_M_S384_L0_m1
champions: $(CHAMP_STD) $(CHAMP_EW)

ALL_BINS    := $(patsubst $(BUILD)/%,%,$(ALL))
PERF_BINS   := $(sort $(patsubst $(BUILD)/%,%,$(PERF)))
RTVOID_BINS := $(patsubst $(BUILD)/%,%,$(RTVOID))
all-list:
	@printf '%s\n' $(ALL_BINS)
perf-list:
	@printf '%s\n' $(PERF_BINS)
rtvoid-list:
	@printf '%s\n' $(RTVOID_BINS)

SASS_BINS ?= $(ALL_BINS)
sass:
	@for b in $(SASS_BINS); do \
	  if [ -x $(BUILD)/$$b ]; then $(CUOBJDUMP) -sass $(BUILD)/$$b > $(BUILD)/$$b.sass; fi; done; echo "sass done"

regs:
	@for f in $(BUILD)/ptxas_*.log; do printf "%-56s " "$$(basename $$f .log | sed s/ptxas_//)"; \
	  grep -oE "Used [0-9]+ registers" $$f | tail -1 | tr -d '\n'; \
	  s=$$(grep -oE "[1-9][0-9]* bytes (stack frame|spill stores|spill loads)" $$f | tr '\n' ' '); \
	  if [ -n "$$s" ]; then printf "  SPILL %s" "$$s"; else printf "  spills=0"; fi; echo; done

audit: $(ALL) $(PERF)
	@./gate_effective_sass.sh $(ALL_BINS) $(PERF_BINS)

gate:
	./gate_correctness_full.sh

clean:
	rm -rf $(BUILD)
