// Probe: does tcgen05.st read its source registers when it is issued, or later?
#include "../../kernel.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>

using recem::TmOp;
using recem::tm_alloc;
using recem::tm_dealloc;
using recem::tm_relinquish;
using recem::tm_wait_st;
using recem::tm_wait_ld;
using recem::tm_addr;

static constexpr int LANES_ = 32;
static constexpr int TM_COLS = 128;

__device__ __forceinline__ uint32_t orig_of(int lane, int i) {
  return 0xA5A50000u | ((uint32_t)lane << 8) | (uint32_t)i;
}
__device__ __forceinline__ uint32_t poison_of(uint32_t pz, int lane, int i) {
  return pz ^ ((uint32_t)lane << 8) ^ (uint32_t)i;
}

template <int W> __device__ __forceinline__ void st_then_poison(uint32_t a, uint32_t* v, uint32_t pz);

template <> __device__ __forceinline__ void st_then_poison<8>(uint32_t a, uint32_t* v, uint32_t pz) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%8], {%0,%1,%2,%3,%4,%5,%6,%7};\n\t"
               "add.u32 %0, %9, 0;\n\tadd.u32 %1, %9, 1;\n\tadd.u32 %2, %9, 2;\n\tadd.u32 %3, %9, 3;\n\tadd.u32 %4, %9, 4;\n\tadd.u32 %5, %9, 5;\n\tadd.u32 %6, %9, 6;\n\tadd.u32 %7, %9, 7;"
               : "+r"(v[0]), "+r"(v[1]), "+r"(v[2]), "+r"(v[3]), "+r"(v[4]), "+r"(v[5]), "+r"(v[6]), "+r"(v[7])
               : "r"(a), "r"(pz) : "memory");
}
template <> __device__ __forceinline__ void st_then_poison<16>(uint32_t a, uint32_t* v, uint32_t pz) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%16], {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15};\n\t"
               "add.u32 %0, %17, 0;\n\tadd.u32 %1, %17, 1;\n\tadd.u32 %2, %17, 2;\n\tadd.u32 %3, %17, 3;\n\tadd.u32 %4, %17, 4;\n\tadd.u32 %5, %17, 5;\n\tadd.u32 %6, %17, 6;\n\tadd.u32 %7, %17, 7;\n\tadd.u32 %8, %17, 8;\n\tadd.u32 %9, %17, 9;\n\tadd.u32 %10, %17, 10;\n\tadd.u32 %11, %17, 11;\n\tadd.u32 %12, %17, 12;\n\tadd.u32 %13, %17, 13;\n\tadd.u32 %14, %17, 14;\n\tadd.u32 %15, %17, 15;"
               : "+r"(v[0]), "+r"(v[1]), "+r"(v[2]), "+r"(v[3]), "+r"(v[4]), "+r"(v[5]), "+r"(v[6]), "+r"(v[7]), "+r"(v[8]), "+r"(v[9]), "+r"(v[10]), "+r"(v[11]), "+r"(v[12]), "+r"(v[13]), "+r"(v[14]), "+r"(v[15])
               : "r"(a), "r"(pz) : "memory");
}

template <> __device__ __forceinline__ void st_then_poison<4>(uint32_t a, uint32_t* v, uint32_t pz) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%4], {%0,%1,%2,%3};\n\t"
               "add.u32 %0, %5, 0;\n\tadd.u32 %1, %5, 1;\n\tadd.u32 %2, %5, 2;\n\tadd.u32 %3, %5, 3;"
               : "+r"(v[0]), "+r"(v[1]), "+r"(v[2]), "+r"(v[3])
               : "r"(a), "r"(pz) : "memory");
}
template <> __device__ __forceinline__ void st_then_poison<32>(uint32_t a, uint32_t* v, uint32_t pz) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%32], {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31};\n\t"
               "add.u32 %0, %33, 0;\n\tadd.u32 %1, %33, 1;\n\tadd.u32 %2, %33, 2;\n\tadd.u32 %3, %33, 3;\n\t"
               "add.u32 %4, %33, 4;\n\tadd.u32 %5, %33, 5;\n\tadd.u32 %6, %33, 6;\n\tadd.u32 %7, %33, 7;\n\t"
               "add.u32 %8, %33, 8;\n\tadd.u32 %9, %33, 9;\n\tadd.u32 %10, %33, 10;\n\tadd.u32 %11, %33, 11;\n\t"
               "add.u32 %12, %33, 12;\n\tadd.u32 %13, %33, 13;\n\tadd.u32 %14, %33, 14;\n\tadd.u32 %15, %33, 15;\n\t"
               "add.u32 %16, %33, 16;\n\tadd.u32 %17, %33, 17;\n\tadd.u32 %18, %33, 18;\n\tadd.u32 %19, %33, 19;\n\t"
               "add.u32 %20, %33, 20;\n\tadd.u32 %21, %33, 21;\n\tadd.u32 %22, %33, 22;\n\tadd.u32 %23, %33, 23;\n\t"
               "add.u32 %24, %33, 24;\n\tadd.u32 %25, %33, 25;\n\tadd.u32 %26, %33, 26;\n\tadd.u32 %27, %33, 27;\n\t"
               "add.u32 %28, %33, 28;\n\tadd.u32 %29, %33, 29;\n\tadd.u32 %30, %33, 30;\n\tadd.u32 %31, %33, 31;"
               : "+r"(v[0]), "+r"(v[1]), "+r"(v[2]), "+r"(v[3]), "+r"(v[4]), "+r"(v[5]), "+r"(v[6]), "+r"(v[7]),
                 "+r"(v[8]), "+r"(v[9]), "+r"(v[10]), "+r"(v[11]), "+r"(v[12]), "+r"(v[13]), "+r"(v[14]), "+r"(v[15]),
                 "+r"(v[16]), "+r"(v[17]), "+r"(v[18]), "+r"(v[19]), "+r"(v[20]), "+r"(v[21]), "+r"(v[22]), "+r"(v[23]),
                 "+r"(v[24]), "+r"(v[25]), "+r"(v[26]), "+r"(v[27]), "+r"(v[28]), "+r"(v[29]), "+r"(v[30]), "+r"(v[31])
               : "r"(a), "r"(pz) : "memory");
}

template <int W, int DIST, int NSTORES, int MINCTA = 1>
__global__ void __launch_bounds__(32, MINCTA)
probe_st_capture(uint32_t* __restrict__ readback, uint32_t* __restrict__ sink, uint32_t pz) {
  __shared__ uint32_t s_base;
  const int lane = (int)threadIdx.x;

  __syncwarp();
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_base), (uint32_t)TM_COLS);
  tm_relinquish();
  __syncthreads();
  const uint32_t base = tm_addr(s_base, 0u, 0u);

  uint32_t v[NSTORES][W];
  #pragma unroll
  for (int s = 0; s < NSTORES; ++s)
    #pragma unroll
    for (int i = 0; i < W; ++i) v[s][i] = orig_of(lane, s * W + i);

  uint32_t spacer = pz;
  #pragma unroll
  for (int d = 0; d < DIST; ++d) spacer = spacer * 1664525u + 1013904223u;

  #pragma unroll
  for (int s = 0; s < NSTORES; ++s)
    st_then_poison<W>(base + (uint32_t)(s * W), v[s], pz ^ (uint32_t)(s * 0x1000));

  uint32_t acc = spacer;
  #pragma unroll
  for (int s = 0; s < NSTORES; ++s)
    #pragma unroll
    for (int i = 0; i < W; ++i) acc ^= v[s][i];
  sink[lane] = acc;

  tm_wait_st();
  __syncwarp();

  uint32_t r[NSTORES][W];
  #pragma unroll
  for (int s = 0; s < NSTORES; ++s) TmOp<W>::ld(base + (uint32_t)(s * W), r[s]);
  tm_wait_ld();

  #pragma unroll
  for (int s = 0; s < NSTORES; ++s)
    #pragma unroll
    for (int i = 0; i < W; ++i) readback[(size_t)lane * (NSTORES * W) + s * W + i] = r[s][i];

  __syncthreads();
  tm_dealloc(s_base, (uint32_t)TM_COLS);
}

#define CK(x) do { cudaError_t e_=(x); if (e_!=cudaSuccess) { \
  std::fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e_)); std::exit(2);} } while(0)

template <int W, int DIST, int NSTORES, int MINCTA = 1>
static void run_variant(int reps) {
  constexpr int N = NSTORES * W;
  const uint32_t pz = 0x5A5A0000u;
  uint32_t *d_rb = nullptr, *d_sink = nullptr;
  CK(cudaMalloc(&d_rb, sizeof(uint32_t) * LANES_ * N));
  CK(cudaMalloc(&d_sink, sizeof(uint32_t) * LANES_));

  long tot_orig = 0, tot_poison = 0, tot_other = 0;
  uint32_t first_other = 0; int first_other_lane = -1, first_other_i = -1;
  std::vector<uint32_t> h(LANES_ * N);
  for (int r = 0; r < reps; ++r) {
    CK(cudaMemset(d_rb, 0xCD, sizeof(uint32_t) * LANES_ * N));
    probe_st_capture<W, DIST, NSTORES, MINCTA><<<1, 32>>>(d_rb, d_sink, pz);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h.data(), d_rb, sizeof(uint32_t) * LANES_ * N, cudaMemcpyDeviceToHost));
    for (int lane = 0; lane < LANES_; ++lane)
      for (int i = 0; i < N; ++i) {
        const uint32_t got = h[(size_t)lane * N + i];
        const uint32_t o = 0xA5A50000u | ((uint32_t)lane << 8) | (uint32_t)i;
        const uint32_t p = (pz ^ (uint32_t)((i / W) * 0x1000)) + (uint32_t)(i % W);
        if (got == o) ++tot_orig;
        else if (got == p) ++tot_poison;
        else { ++tot_other;
               if (first_other_lane < 0) { first_other = got; first_other_lane = lane; first_other_i = i; } }
      }
  }
  const long tot = (long)LANES_ * N * reps;
  const char* verdict = (tot_other != 0) ? "RAW (neither pattern - report verbatim)"
                      : (tot_poison == 0) ? "CAPTURE-AT-ISSUE"
                      : (tot_orig == 0)   ? "LATE-READ"
                                          : "SPLIT (both patterns present)";
  std::printf("  x%-2d DIST=%d NSTORES=%d MINCTA=%-2d | words %6ld | orig %6ld  poison %6ld  other %6ld | %s\n",
              W, DIST, NSTORES, MINCTA, tot, tot_orig, tot_poison, tot_other, verdict);
  if (tot_other)
    std::printf("      first non-matching word: lane %d word %d = 0x%08x\n",
                first_other_lane, first_other_i, first_other);
  std::fflush(stdout);
  CK(cudaFree(d_rb)); CK(cudaFree(d_sink));
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const int reps = (argc > 1) ? std::atoi(argv[1]) : 1;
  int dev = 0; CK(cudaGetDevice(&dev));
  cudaDeviceProp pr{}; CK(cudaGetDeviceProperties(&pr, dev));
  std::printf("tcgen05.st SOURCE-CAPTURE PROBE - device %d: %s, %d SMs, sm_%d%d\n",
              dev, pr.name, pr.multiProcessorCount, pr.major, pr.minor);
  std::printf("reps=%d.  ORIGINAL read back => the store captured its sources at issue;\n"
              "POISON => it read them late and the join/sink machinery is load-bearing.\n"
              "RUN gate_effective_window.sh FIRST: this probe is VOID unless the overwrite\n"
              "provably sits between the STTM and its fence in the emitted code.\n\n", reps);
  run_variant<8,  0, 1>(reps);
  run_variant<16, 0, 1>(reps);
  run_variant<16, 1, 1>(reps);
  run_variant<16, 2, 1>(reps);
  run_variant<16, 0, 2>(reps);
  run_variant<8,  0, 4>(reps);
  run_variant<8,  0, 8>(reps);
  run_variant<16, 0, 4>(reps);
  run_variant<8,  1, 8>(reps);
  run_variant<8,  0, 4, 12>(reps);
  run_variant<16, 0, 4, 12>(reps);
  run_variant<16, 0, 4, 16>(reps);
  run_variant<16, 0, 6, 16>(reps);
  run_variant<16, 0, 8, 20>(reps);
  run_variant<4,  0, 1>(reps);
  run_variant<4,  0, 8>(reps);
  run_variant<4,  0, 8, 12>(reps);
  run_variant<4,  0, 16, 16>(reps);
  run_variant<4,  0, 16, 20>(reps);
  run_variant<32, 0, 1>(reps);
  run_variant<32, 0, 2>(reps);
  run_variant<32, 0, 2, 12>(reps);
  run_variant<32, 0, 2, 16>(reps);
  run_variant<32, 0, 4, 20>(reps);
  run_variant<16, 0, 2, 40>(reps);
  run_variant<16, 0, 2, 32>(reps);
  run_variant<16, 0, 3, 32>(reps);
  run_variant<16, 0, 4, 24>(reps);
  run_variant<16, 0, 4, 26>(reps);
  run_variant<16, 0, 4, 28>(reps);
  run_variant<16, 0, 6, 18>(reps);
  run_variant<32, 0, 1, 40>(reps);
  run_variant<32, 0, 1, 36>(reps);
  run_variant<32, 0, 2, 24>(reps);
  run_variant<32, 0, 2, 26>(reps);
  run_variant<32, 0, 2, 28>(reps);
  run_variant<32, 0, 3, 20>(reps);
  run_variant<16, 0, 5, 20>(reps);
  run_variant<16, 0, 5, 21>(reps);
  run_variant<16, 0, 5, 22>(reps);
  run_variant<16, 0, 5, 23>(reps);
  run_variant<16, 0, 6, 17>(reps);
  run_variant<16, 0, 6, 19>(reps);
  run_variant<16, 0, 7, 15>(reps);
  run_variant<16, 0, 7, 16>(reps);
  run_variant<16, 0, 7, 17>(reps);
  run_variant<16, 0, 8, 15>(reps);
  run_variant<16, 0, 8, 16>(reps);
  std::printf("\nNo default is changed by this file.  ST_JOIN and the WAR audit move only on a\n"
              "CONFIRMED capture-at-issue verdict.\n");
  return 0;
}
