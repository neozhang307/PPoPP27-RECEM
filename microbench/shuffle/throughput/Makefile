# Builds measure_shfl. SM_ARCH=100 (GB200) or 103 (B300).
CUDA_HOME ?= $(firstword $(wildcard /opt/nvidia/hpc_sdk/Linux_$(shell uname -m)/26.3/cuda) $(wildcard /shared/software/hpc_sdk/Linux_$(shell uname -m)/26.3/cuda))
NVCC      := $(CUDA_HOME)/bin/nvcc
CUOBJDUMP := $(CUDA_HOME)/bin/cuobjdump

SM_ARCH ?= 103
GENCODE := -gencode arch=compute_$(SM_ARCH),code=sm_$(SM_ARCH)
NVFLAGS := -O3 -std=c++17 -Xptxas -v -lineinfo --expt-relaxed-constexpr $(GENCODE)

BUILD := build

all: $(BUILD)/shfl sass

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/shfl: measure_shfl.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) $< -o $@ 2> $(BUILD)/ptxas_shfl.log; \
	  grep -E "spill|bytes stack frame" $(BUILD)/ptxas_shfl.log | sort | uniq -c | head -20

sass: $(BUILD)/shfl
	$(CUOBJDUMP) -sass $(BUILD)/shfl > $(BUILD)/shfl.sass

audit: sass
	python3 gate_effective_sass.py $(BUILD)/shfl.sass

spill-gate:
	@echo "== spill / stack-frame audit (must be all-zero) =="
	@for f in $(BUILD)/ptxas_*.log; do \
	  echo "-- $$f"; \
	  grep -E "spill" $$f | grep -v " 0 bytes spill" | grep -v "^$$" || true; \
	  grep -cE " 0 bytes stack frame, +0 bytes spill stores, +0 bytes spill loads" $$f; \
	done
	@echo "== LDL/STL audit (must be empty) =="
	@for f in $(BUILD)/*.sass; do echo "-- $$f"; grep -cE "\bLDL\b|\bSTL\b" $$f || true; done

clean:
	rm -rf $(BUILD)

.PHONY: all sass audit spill-gate clean
