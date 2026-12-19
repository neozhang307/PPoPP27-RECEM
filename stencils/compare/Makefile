# Builds the comparison harness of each tree.
CUDA_HOME ?= $(firstword $(wildcard /shared/software/hpc_sdk/Linux_$(shell uname -m)/26.3/cuda) \
                         $(wildcard /opt/nvidia/hpc_sdk/Linux_$(shell uname -m)/26.3/cuda))
NVCC      := $(CUDA_HOME)/bin/nvcc
CUOBJDUMP := $(CUDA_HOME)/bin/cuobjdump
BUILD     := build

COMMON := -O3 -std=c++17 -Xptxas -v -lineinfo --expt-relaxed-constexpr -Xcompiler -fopenmp
SM_ARCH ?= 103a
ARCH_A := -gencode arch=compute_$(SM_ARCH),code=sm_$(SM_ARCH)
LIBS   := -lcuda -lgomp

TREES := 2dstar 2dbox 3dstar 3dbox 3dpoisson

CFG_NAME  ?= default
CFG_FLAGS ?=

define CMP_RULE
$(BUILD)/$(2): $(3) $(wildcard ../$(1)/kernel.cuh) ../$(1)/main.cu compare_engine.cuh Makefile
	@mkdir -p $(BUILD)
	@echo "$(NVCC) $(COMMON) $(ARCH_A) $(CFG_FLAGS) $(3) -o $(BUILD)/$(2) $(LIBS)" >> $(BUILD)/build_cmds.log
	$(NVCC) $(COMMON) $(ARCH_A) $(CFG_FLAGS) $(3) -o $$@ $(LIBS) 2> $(BUILD)/ptxas_$(2).log
	@printf "%-32s " "$(2)"; grep -E "Used [0-9]+ registers" $(BUILD)/ptxas_$(2).log | tail -1 || true
	@if grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' $(BUILD)/ptxas_$(2).log; then \
	   b=$$$$(grep -oE '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' $(BUILD)/ptxas_$(2).log | tr '\n' ' '); \
	   printf "*** SPILL: %s %s-- RECORDED, NOT QUOTABLE\n" "$(2)" "$$$$b"; fi
endef

$(foreach t,$(TREES),$(eval $(call CMP_RULE,$(t),c_$(t)_$(CFG_NAME),compare_$(t).cu)))
$(foreach t,$(TREES),$(eval $(call CMP_RULE,$(t),ref_$(t)_$(CFG_NAME),../$(t)/main.cu)))

$(foreach t,$(TREES),$(eval pair_$(t): $(BUILD)/c_$(t)_$(CFG_NAME) $(BUILD)/ref_$(t)_$(CFG_NAME)))

all: $(foreach t,$(TREES),$(BUILD)/c_$(t)_$(CFG_NAME) $(BUILD)/ref_$(t)_$(CFG_NAME))

sassid:
	@mkdir -p $(BUILD)
	@rm -f $(BUILD)/sass_identity_$(CFG_NAME).tsv
	@echo "tree	cfg	c_sha256	ref_sha256	verdict" > $(BUILD)/sass_identity_$(CFG_NAME).tsv
	@for t in $(TREES); do \
	  c=$(BUILD)/c_$${t}_$(CFG_NAME); r=$(BUILD)/ref_$${t}_$(CFG_NAME); \
	  if [ ! -x $$c ] || [ ! -x $$r ]; then echo "$$t	$(CFG_NAME)	-	-	MISSING-BINARY" >> $(BUILD)/sass_identity_$(CFG_NAME).tsv; continue; fi; \
	  $(CUOBJDUMP) -sass $$c | sh sass_norm.sh > $$c.sass.norm; \
	  $(CUOBJDUMP) -sass $$r | sh sass_norm.sh > $$r.sass.norm; \
	  ch=$$(sha256sum $$c.sass.norm | cut -d' ' -f1); \
	  rh=$$(sha256sum $$r.sass.norm | cut -d' ' -f1); \
	  v=$$([ "$$ch" = "$$rh" ] && echo IDENTICAL || echo DIFFER); \
	  echo "$$t	$(CFG_NAME)	$$ch	$$rh	$$v" >> $(BUILD)/sass_identity_$(CFG_NAME).tsv; \
	done; \
	column -t $(BUILD)/sass_identity_$(CFG_NAME).tsv; \
	! grep -q "DIFFER\|MISSING" $(BUILD)/sass_identity_$(CFG_NAME).tsv

regs:
	@for f in $(BUILD)/ptxas_*.log; do printf "%-36s " "$$(basename $$f .log | sed s/ptxas_//)"; \
	  grep -oE "Used [0-9]+ registers" $$f | tail -1 | tr -d '\n'; \
	  s=$$(grep -oE "[1-9][0-9]* bytes (stack frame|spill stores|spill loads)" $$f | tr '\n' ' '); \
	  if [ -n "$$s" ]; then printf "  SPILL %s" "$$s"; else printf "  spills=0"; fi; echo; done

clean:
	rm -rf $(BUILD)

.PHONY: all sassid regs clean $(foreach t,$(TREES),pair_$(t))
