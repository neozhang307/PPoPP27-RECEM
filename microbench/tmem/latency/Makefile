# Builds the tcgen05 latency benchmarks. SM_ARCH=100a (GB200) or 103a (B300).
CUDA_HOME ?= $(firstword $(wildcard /opt/nvidia/hpc_sdk/Linux_$(shell uname -m)/26.3/cuda) \
                         $(wildcard /shared/software/hpc_sdk/Linux_$(shell uname -m)/26.3/cuda))
NVCC      := $(CUDA_HOME)/bin/nvcc
CUOBJDUMP := $(CUDA_HOME)/bin/cuobjdump
SM_ARCH   ?= 103a
GENCODE   := -gencode arch=compute_$(SM_ARCH),code=sm_$(SM_ARCH)
BUILD     := build
NVFLAGS   := -O3 -std=c++17 -Xptxas -v -lineinfo --expt-relaxed-constexpr $(GENCODE) -I../common
SHAPE_OPS := ../../common/shape_ops.cuh
RAW       := ../../../bench/results/tmem_latency/raw/build

all: $(BUILD)/ldst_latency sass cp shift

$(BUILD):
	mkdir -p $(BUILD) $(RAW)

$(BUILD)/ldst_latency: measure_ldst_latency.cu $(SHAPE_OPS) | $(BUILD)
	$(NVCC) $(NVFLAGS) $< -o $@ 2> $(BUILD)/ptxas_ldst_latency.log; \
	  cp $(BUILD)/ptxas_ldst_latency.log $(RAW)/ptxas_ldst_latency.log; \
	  echo "== spill/stack audit (must be empty) =="; \
	  grep -E "spill|bytes stack frame" $(BUILD)/ptxas_ldst_latency.log | grep -vE " 0 bytes stack frame,  0 bytes spill stores, 0 bytes spill loads" || echo "  clean"

sass: $(BUILD)/ldst_latency
	$(CUOBJDUMP) -sass $(BUILD)/ldst_latency > $(BUILD)/ldst_latency.sass
	gzip -c $(BUILD)/ldst_latency.sass > $(RAW)/ldst_latency.sass.gz
	@echo "== LDL/STL audit (must be 0) =="; grep -cE "\bLDL\b|\bSTL\b" $(BUILD)/ldst_latency.sass || true
	@echo "== WARPSYNC audit (informational) =="; grep -cE "WARPSYNC" $(BUILD)/ldst_latency.sass || true

cp: $(BUILD)/cp_latency cpsass

$(BUILD)/cp_latency: measure_cp_latency.cu $(SHAPE_OPS) | $(BUILD)
	$(NVCC) $(NVFLAGS) $< -o $@ 2> $(BUILD)/ptxas_cp_latency.log; \
	  cp $(BUILD)/ptxas_cp_latency.log $(RAW)/ptxas_cp_latency.log; \
	  echo "== cp_latency spill/stack audit (must be empty) =="; \
	  grep -E "spill|bytes stack frame" $(BUILD)/ptxas_cp_latency.log | grep -vE " 0 bytes stack frame,  0 bytes spill stores, 0 bytes spill loads" || echo "  clean"

cpsass: $(BUILD)/cp_latency
	$(CUOBJDUMP) -sass $(BUILD)/cp_latency > $(BUILD)/cp_latency.sass
	gzip -c $(BUILD)/cp_latency.sass > $(RAW)/cp_latency.sass.gz
	@echo "== cp_latency LDL/STL audit (must be 0) =="; grep -cE "\bLDL\b|\bSTL\b" $(BUILD)/cp_latency.sass || true
	@echo "== cp_latency WARPSYNC audit (informational) =="; grep -cE "WARPSYNC" $(BUILD)/cp_latency.sass || true

clean:
	rm -rf $(BUILD)

.PHONY: all sass cp cpsass shift clean

shift: $(BUILD)/shift_latency

$(BUILD)/shift_latency: measure_shift_latency.cu $(SHAPE_OPS) | $(BUILD)
	$(NVCC) $(NVFLAGS) $< -o $@ 2> $(BUILD)/ptxas_shift_latency.log; \
	  echo "== shift_latency spill/stack audit (must be empty) =="; \
	  grep -E "spill|bytes stack frame" $(BUILD)/ptxas_shift_latency.log | grep -vE " 0 bytes stack frame,  0 bytes spill stores, 0 bytes spill loads" || echo "  clean"
