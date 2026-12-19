# Builds the tcgen05 throughput benchmarks. SM_ARCH=100a (GB200) or 103a (B300).
# NSM=<number of SMs> replaces the default of 148.
CUDA_HOME ?= $(firstword $(wildcard /opt/nvidia/hpc_sdk/Linux_$(shell uname -m)/26.3/cuda) \
                         $(wildcard /shared/software/hpc_sdk/Linux_$(shell uname -m)/26.3/cuda))
NVCC := $(CUDA_HOME)/bin/nvcc
CUOBJDUMP := $(CUDA_HOME)/bin/cuobjdump
SM_ARCH ?= 103a
GENCODE := -gencode arch=compute_$(SM_ARCH),code=sm_$(SM_ARCH)
NVFLAGS := -O3 -std=c++17 $(GENCODE) -Xptxas -v -lineinfo --expt-relaxed-constexpr -I../../common
SHAPE_OPS := ../../common/shape_ops.cuh
ifneq ($(strip $(NSM)),)
NVFLAGS += -DNSM_OVERRIDE=$(NSM)
endif
BUILD := build
RAW := ../../../bench/results/tmem_throughput/raw/build

.PHONY: all spill-gate sass cp shift clean
all: $(BUILD)/ldst_throughput spill-gate sass cp shift

$(BUILD):
	mkdir -p $@

$(BUILD)/ldst_throughput: measure_ldst_throughput.cu $(SHAPE_OPS) | $(BUILD)
	$(NVCC) $(NVFLAGS) $< -o $@ 2> $(BUILD)/ptxas_ldst_throughput.log
	@mkdir -p $(RAW) && cp $(BUILD)/ptxas_ldst_throughput.log $(RAW)/ 2>/dev/null || true

spill-gate:
	@grep -E "stack frame|spill" $(BUILD)/ptxas_ldst_throughput.log | sort -u | head -80 || true
	@if grep -Eq "[1-9][0-9]* bytes stack frame|[1-9][0-9]* bytes spill" $(BUILD)/ptxas_ldst_throughput.log; \
	  then echo "STACK/SPILLS DETECTED"; exit 1; else echo "SPILL_GATE_V2,PASS"; fi

sass:
	@if [ -f $(BUILD)/ldst_throughput ]; then \
	  $(CUOBJDUMP) -sass $(BUILD)/ldst_throughput > $(BUILD)/ldst_throughput.sass; \
	  gzip -f -k $(BUILD)/ldst_throughput.sass; \
	  mkdir -p $(RAW) && cp $(BUILD)/ldst_throughput.sass.gz $(RAW)/ 2>/dev/null || true; \
	  echo "SASS_V2,dumped"; fi

clean:
	rm -rf $(BUILD)

cp: $(BUILD)/cp_throughput
$(BUILD)/cp_throughput: measure_cp_throughput.cu $(SHAPE_OPS) | $(BUILD)
	$(NVCC) $(NVFLAGS) $< -o $@ 2> $(BUILD)/ptxas_cp_throughput.log
	@grep -E "spill|bytes stack frame" $(BUILD)/ptxas_cp_throughput.log | grep -vE " 0 bytes stack frame,  0 bytes spill stores, 0 bytes spill loads" || echo "  cp_throughput clean"

SHIFT_RAW := ../../../bench/results/tmem_shift/raw/build
shift: $(BUILD)/shift_throughput
$(BUILD)/shift_throughput: measure_shift_throughput.cu $(SHAPE_OPS) | $(BUILD)
	$(NVCC) $(NVFLAGS) $< -o $@ 2> $(BUILD)/ptxas_shift_throughput.log
	@grep -E "spill|bytes stack frame" $(BUILD)/ptxas_shift_throughput.log | grep -vE " 0 bytes stack frame,  0 bytes spill stores, 0 bytes spill loads" || echo "  shift_throughput clean"
	@$(CUOBJDUMP) -sass $@ > $(BUILD)/shift_throughput.sass
	@mkdir -p $(SHIFT_RAW) && cp $(BUILD)/ptxas_shift_throughput.log $(SHIFT_RAW)/ && \
	  gzip -c $(BUILD)/shift_throughput.sass > $(SHIFT_RAW)/shift_throughput.sass.gz
	@echo "== shift_throughput LDL/STL audit (must be 0) =="; grep -cE "\bLDL\b|\bSTL\b" $(BUILD)/shift_throughput.sass || true
