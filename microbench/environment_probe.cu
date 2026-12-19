// Prints the device properties and runs one TMEM allocation and release.
#include <cstdio>
#include <cuda_runtime.h>

__global__ void tmem_smoke(unsigned* base_out) {
  __shared__ __align__(16) unsigned taddr;
  unsigned saddr = (unsigned)__cvta_generic_to_shared(&taddr);
  if (threadIdx.x < 32) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;" ::"r"(saddr));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();
  unsigned tmemaddr = taddr;
  __syncthreads();
  if (threadIdx.x < 32) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;" ::"r"(tmemaddr));
  }
  if (threadIdx.x == 0) *base_out = tmemaddr;
}

int main() {
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  printf("name=%s cc=%d.%d SMs=%d\n", p.name, p.major, p.minor, p.multiProcessorCount);
  printf("smemPerSM=%zu smemPerBlockOptin=%zu regsPerSM=%d regsPerBlock=%d\n",
         p.sharedMemPerMultiprocessor, p.sharedMemPerBlockOptin, p.regsPerMultiprocessor,
         p.regsPerBlock);
  printf("L2=%d MiB memBus=%dbit coopLaunch=%d\n", p.l2CacheSize >> 20, p.memoryBusWidth,
         p.cooperativeLaunch);

  unsigned *d_base, h_base = 0xffffffffu;
  cudaMalloc(&d_base, 4);
  tmem_smoke<<<1, 128>>>(d_base);
  cudaError_t e = cudaDeviceSynchronize();
  cudaMemcpy(&h_base, d_base, 4, cudaMemcpyDeviceToHost);
  printf("tcgen05 smoke: %s (tmem base=0x%x)\n", e == cudaSuccess ? "OK" : cudaGetErrorString(e),
         h_base);
  return e == cudaSuccess ? 0 : 1;
}
