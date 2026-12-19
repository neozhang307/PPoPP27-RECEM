# Builds measure_smem_throughput. SM_ARCH=100a (GB200) or 103a (B300).
CUDA_HOME ?= $(firstword $(wildcard /opt/nvidia/hpc_sdk/Linux_$(shell uname -m)/26.3/cuda) \
                         $(wildcard /shared/software/hpc_sdk/Linux_$(shell uname -m)/26.3/cuda))
NVCC      := $(CUDA_HOME)/bin/nvcc
CUOBJDUMP := $(CUDA_HOME)/bin/cuobjdump
SM_ARCH   ?= 103a
GENCODE   := -gencode arch=compute_$(SM_ARCH),code=sm_$(SM_ARCH)
NVFLAGS   := -O3 -std=c++17 $(GENCODE) -Xptxas -v -lineinfo --expt-relaxed-constexpr
ifneq ($(strip $(NSM)),)
NVFLAGS += -DNSM_OVERRIDE=$(NSM)
endif
BUILD := build
BIN   := $(BUILD)/smem_throughput
LOG   := $(BUILD)/ptxas_smem_throughput.log

.PHONY: all spill-gate sass audit portability clean
all: $(BIN) spill-gate sass

$(BUILD):
	mkdir -p $@

$(BIN): measure_smem_throughput.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) $< -o $@ 2> $(LOG)

spill-gate:
	@grep -E "stack frame|spill" $(LOG) | grep -vE "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" | head -40 || true
	@if grep -Eq "[1-9][0-9]* bytes stack frame|[1-9][0-9]* bytes spill" $(LOG); \
	  then echo "SPILL_GATE,FAIL"; exit 1; else echo "SPILL_GATE,PASS"; fi

sass:
	@if [ -f $(BIN) ]; then $(CUOBJDUMP) -sass $(BIN) > $(BUILD)/smem_throughput.sass; \
	  gzip -f -k $(BUILD)/smem_throughput.sass; echo "SASS,dumped"; fi

audit: sass
	python3 gate_effective_sass_smem.py $(BUILD)/smem_throughput.sass

portability: | $(BUILD)
	$(NVCC) -O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Xptxas -v \
	  --expt-relaxed-constexpr -DNSM_OVERRIDE=152 measure_smem_throughput.cu \
	  -o $(BUILD)/portability_100a 2> $(BUILD)/ptxas_portability_100a.log
	$(NVCC) -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a -Xptxas -v \
	  --expt-relaxed-constexpr -DNSM_OVERRIDE=148 measure_smem_throughput.cu \
	  -o $(BUILD)/portability_103a 2> $(BUILD)/ptxas_portability_103a.log
	@for f in $(BUILD)/ptxas_portability_100a.log $(BUILD)/ptxas_portability_103a.log; do \
	  if grep -Eq "[1-9][0-9]* bytes stack frame|[1-9][0-9]* bytes spill" $$f; \
	    then echo "PORTABILITY,$$f,SPILL"; exit 1; fi; done
	@echo "PORTABILITY,PASS,sm_100a + sm_103a build clean"

clean:
	rm -rf $(BUILD)
