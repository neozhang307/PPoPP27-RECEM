# Builds the tcgen05.st source-register probe.
CUDA_HOME ?= $(firstword $(wildcard /shared/software/hpc_sdk/Linux_$(shell uname -m)/26.3/cuda) \
                         $(wildcard /opt/nvidia/hpc_sdk/Linux_$(shell uname -m)/26.3/cuda))
NVCC      := $(CUDA_HOME)/bin/nvcc
CUOBJDUMP := $(CUDA_HOME)/bin/cuobjdump
SM_ARCH   ?= 100a
FLAGS     := -O3 -std=c++17 -Xptxas -v -lineinfo --expt-relaxed-constexpr \
             -gencode arch=compute_$(SM_ARCH),code=sm_$(SM_ARCH) -I../..
.PHONY: all window sass run clean
all: build/measure_st_capture
build/measure_st_capture: measure_st_capture.cu ../../kernel.cuh Makefile
	@mkdir -p build
	$(NVCC) $(FLAGS) measure_st_capture.cu -o $@ -lcuda 2> build/ptxas.log; rc=$$?; \
	 grep -E "Used [0-9]+ registers|spill" build/ptxas.log | tail -4; exit $$rc
window: build/measure_st_capture
	@./gate_effective_window.sh
sass: build/measure_st_capture
	@$(CUOBJDUMP) -sass build/measure_st_capture > build/probe.sass && echo "build/probe.sass"
run: build/measure_st_capture
	@./gate_effective_window.sh || echo "*** some variants are VOID - quote only the valid ones ***"
	@./build/measure_st_capture $(REPS)
clean:
	rm -rf build
