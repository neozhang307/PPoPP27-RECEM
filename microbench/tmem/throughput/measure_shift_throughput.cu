// Throughput of tcgen05.shift (cta_group::1, down).
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <unistd.h>

#include "../../common/shape_ops.cuh"

#define CK(x) do { cudaError_t e_=(x); if(e_!=cudaSuccess){                 \
  fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e_)); \
  exit(2); } } while(0)

static constexpr uint32_t NCOLS = 512;
static constexpr int Q1_WARPS = 8;
static constexpr int MAX_WARPS = 4;
static constexpr int BALLAST_BYTES = 131584;

__device__ __forceinline__ void shift_down(uint32_t a) {
  asm volatile("tcgen05.shift.cta_group::1.down [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void shift_commit(uint32_t bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t phase) {
  uint32_t done = 0;
  do {
    asm volatile("{ .reg .pred p;"
                 " mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2;"
                 " selp.u32 %0,1,0,p; }"
                 : "=r"(done) : "r"(bar), "r"(phase) : "memory");
  } while (!done);
}
__device__ __forceinline__ uint32_t opaque_and(uint32_t value,
                                                uint32_t runtime_mask) {
  uint32_t out;
  asm volatile("and.b32 %0, %1, %2;"
               : "=r"(out) : "r"(value), "r"(runtime_mask));
  return out;
}
__device__ __forceinline__ uint32_t smid() {
  uint32_t x;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(x));
  return x;
}
__device__ __forceinline__ void assert_base_zero(uint32_t base) {
  if (base != 0u) asm volatile("trap;");
}

__device__ __forceinline__ void seed_quadrant(uint32_t base, int quadrant,
                                              int lane) {
  const uint32_t qlane = (uint32_t)(quadrant * 32);
  const uint32_t row = qlane + (uint32_t)lane;
  #pragma unroll 1
  for (int g = 0; g < 16; ++g) {
    uint32_t v[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j)
      v[j] = enc_rc(row, (uint32_t)(g * 32 + j));
    st_32x32b_x32(tm_addr(base, qlane, (uint32_t)(g * 32)), v);
    if ((g & 3) == 3) tm_wait_st();
  }
  tm_wait_st();
}

__global__ void __launch_bounds__(Q1_WARPS * 32, 1)
kSemantics(uint32_t* out, uint32_t t_lane, uint32_t t_col, int nshifts) {
  __shared__ __align__(16) uint32_t s_base[4];
  __shared__ __align__(8) uint64_t s_bar;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (warp == 0) {
    tm_alloc((uint32_t)__cvta_generic_to_shared(&s_base[0]), NCOLS);
    tm_relinquish();
  }
  __syncthreads();
  const uint32_t base = s_base[0];
  assert_base_zero(base);
  const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&s_bar);
  if (tid == 0) mbar_init(bar, 1);
  if (warp < 4) seed_quadrant(base, warp, lane);
  if (warp < 4) tm_fence_before();
  __syncthreads();
  tm_fence_after();

  uint32_t phase = 0;
  const uint32_t a = tm_addr(base, t_lane, t_col);
  #pragma unroll 1
  for (int s = 0; s < nshifts; ++s) {
    if (tid == 0) {
      shift_down(a);
      shift_commit(bar);
    }
    mbar_wait(bar, phase);
    phase ^= 1;
    tm_fence_after();
  }
  __syncthreads();

  const uint32_t qlane = (uint32_t)((warp & 3) * 32);
  #pragma unroll 1
  for (int g = 0; g < 16; ++g) {
    uint32_t v[32];
    ld_32x32b_x32(tm_addr(base, qlane, (uint32_t)(g * 32)), v);
    tm_wait_ld();
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
      const size_t i = ((size_t)warp * 32u + (size_t)lane) * 512u
                     + (size_t)(g * 32 + j);
      out[i] = v[j];
    }
  }
  tm_fence_before();
  __syncthreads();
  if (warp == 0) tm_dealloc(base, NCOLS);
}

__global__ void __launch_bounds__(32, 1)
kCompletion(uint32_t* out, int trials, int variant) {
  __shared__ __align__(16) uint32_t s_base[4];
  __shared__ __align__(8) uint64_t s_bar;
  const int lane = (int)threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_base[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_base[0];
  assert_base_zero(base);
  const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&s_bar);
  if (lane == 0) mbar_init(bar, 1);
  __syncwarp();
  uint32_t phase = 0;
  for (int t = 0; t < trials; ++t) {
    uint32_t x[1] = { enc_rc((uint32_t)lane, (uint32_t)(t & 511)) };
    st_32x32b_x1(base, x);
    tm_wait_st();
    tm_fence_before();
    __syncwarp();
    tm_fence_after();

    if (lane == 0) {
      shift_down(base);
      if (variant != 2) shift_commit(bar);
    }
    if (variant == 0 || variant == 3) mbar_wait(bar, phase);
    if (variant == 0 || variant == 1) tm_fence_after();

    uint32_t v[1];
    ld_32x32b_x1(base, v);
    tm_wait_ld();
    out[(size_t)t * 32u + (size_t)lane] = v[0];

    if (variant == 1) {
      mbar_wait(bar, phase);
      tm_fence_after();
    } else if (variant == 2) {
      if (lane == 0) shift_commit(bar);
      mbar_wait(bar, phase);
      tm_fence_after();
    } else if (variant == 3) {
      tm_fence_after();
    }
    phase ^= 1;
    __syncwarp();
  }
  tm_fence_before();
  __syncwarp();
  tm_dealloc(base, NCOLS);
}

__global__ void __launch_bounds__(32, 1)
kIssueModel(uint32_t* sink, int reps, int mode) {
  __shared__ __align__(16) uint32_t s_base[4];
  __shared__ __align__(8) uint64_t s_bar;
  const int lane = (int)threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_base[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_base[0];
  assert_base_zero(base);
  const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&s_bar);
  if (lane == 0) mbar_init(bar, mode == 0 ? 1u : 32u);
  __syncwarp();
  uint32_t phase = 0;
  #pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const bool issue = (mode == 0) ? (lane == 0) : true;
    const uint32_t q = (mode == 2) ? (uint32_t)((lane & 3) * 32) : 0u;
    if (issue) {
      shift_down(tm_addr(base, q, (uint32_t)(r & 7) * 8u));
      shift_commit(bar);
    }
    mbar_wait(bar, phase);
    phase ^= 1;
    tm_fence_after();
  }
  uint32_t v[1];
  ld_32x32b_x1(base, v);
  tm_wait_ld();
  sink[lane] = v[0];
  tm_fence_before();
  __syncwarp();
  tm_dealloc(base, NCOLS);
}

__global__ void __launch_bounds__(32, 1)
kLdAnchor(uint64_t* out, uint32_t* sink, int R, uint32_t runtime_mask) {
  __shared__ __align__(16) uint32_t s_base[4];
  const int lane = (int)threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_base[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_base[0];
  assert_base_zero(base);
  (void)runtime_mask;
  uint32_t z[1] = {0};
  st_32x32b_x1(base, z);
  tm_wait_st();
  uint32_t addr = base, v[1] = {0};
  uint64_t t0 = tm_clock64();
  #pragma unroll 1
  for (int r = 0; r < R; ++r) {
    ld_32x32b_x1(addr, v);
    addr = base + v[0];
  }
  uint64_t t1 = tm_clock64();
  uint64_t t2 = tm_clock64();
  #pragma unroll 1
  for (int r = 0; r < 3 * R; ++r) {
    ld_32x32b_x1(addr, v);
    addr = base + v[0];
  }
  uint64_t t3 = tm_clock64();
  sink[lane] = addr ^ v[0];
  tm_fence_before();
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if (lane == 0) {
    out[0] = t1 - t0;
    out[1] = t3 - t2;
    out[2] = base;
  }
}

__global__ void __launch_bounds__(32, 1)
kShiftChain(uint64_t* out, uint32_t* sink, int R, uint32_t runtime_mask) {
  __shared__ __align__(16) uint32_t s_base[4];
  __shared__ __align__(8) uint64_t s_bar;
  const int lane = (int)threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_base[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_base[0];
  assert_base_zero(base);
  (void)runtime_mask;
  const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&s_bar);
  if (lane == 0) mbar_init(bar, 1);
  uint32_t z[32] = {};
  st_32x32b_x32(base, z);
  tm_wait_st();
  tm_fence_before();
  __syncwarp();
  tm_fence_after();

  uint32_t addr = base, v[1] = {0}, phase = 0;
  uint64_t t0 = tm_clock64();
  #pragma unroll 1
  for (int r = 0; r < R; ++r) {
    if (lane == 1) { shift_down(addr); shift_commit(bar); }
    mbar_wait(bar, phase); phase ^= 1;
    tm_fence_after();
    ld_32x32b_x1(addr, v);
    tm_wait_ld();
    addr = base + v[0];
  }
  uint64_t t1 = tm_clock64();
  uint64_t t2 = tm_clock64();
  #pragma unroll 1
  for (int r = 0; r < 3 * R; ++r) {
    if (lane == 1) { shift_down(addr); shift_commit(bar); }
    mbar_wait(bar, phase); phase ^= 1;
    tm_fence_after();
    ld_32x32b_x1(addr, v);
    tm_wait_ld();
    addr = base + v[0];
  }
  uint64_t t3 = tm_clock64();
  sink[lane] = addr ^ v[0];
  tm_fence_before();
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if (lane == 0) {
    out[0] = t1 - t0;
    out[1] = t3 - t2;
    out[2] = base;
  }
}

template <int D>
__global__ void __launch_bounds__(32, 1)
kShiftIssue(uint64_t* out, uint32_t* sink, int R, uint32_t runtime_salt) {
  __shared__ __align__(16) uint32_t s_base[4];
  __shared__ __align__(8) uint64_t s_bar;
  const int lane = (int)threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_base[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_base[0];
  assert_base_zero(base);
  const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&s_bar);
  if (lane == 0) mbar_init(bar, 1);
  __syncwarp();
  constexpr uint32_t footprint = (uint32_t)(D * 8);
  constexpr uint32_t npos = 512u / footprint;
  uint32_t phase = 0, pos = runtime_salt & (npos - 1u);

  auto batch = [&](int reps) {
    #pragma unroll 1
    for (int r = 0; r < reps; ++r) {
      const uint32_t col0 = pos * footprint;
      if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < D; ++j)
          shift_down(base + col0 + (uint32_t)(j * 8));
        shift_commit(bar);
      }
      mbar_wait(bar, phase); phase ^= 1;
      tm_fence_after();
      pos = (pos + 1u) & (npos - 1u);
    }
  };

  uint64_t t0 = tm_clock64();
  batch(R);
  uint64_t t1 = tm_clock64();
  uint64_t t2 = tm_clock64();
  batch(3 * R);
  uint64_t t3 = tm_clock64();
  uint32_t v[1];
  ld_32x32b_x1(base, v);
  tm_wait_ld();
  sink[lane] = v[0] ^ pos;
  tm_fence_before();
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if (lane == 0) {
    out[0] = t1 - t0;
    out[1] = t3 - t2;
    out[2] = base;
  }
}

struct Tele {
  uint64_t t0, t1;
  uint32_t sink, base;
};

template <int D, int NW>
__global__ void __launch_bounds__(NW * 32, 1)
kEnvelope(int iters, Tele* tele, uint32_t* sinks, uint32_t* smids) {
  extern __shared__ __align__(16) unsigned char dyn[];
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  uint32_t* s_base = reinterpret_cast<uint32_t*>(dyn);
  uint64_t* s_bar = reinterpret_cast<uint64_t*>(dyn + 16);
  if (tid == 0) smids[blockIdx.x] = smid();
  if (warp == 0) {
    tm_alloc((uint32_t)__cvta_generic_to_shared(s_base), NCOLS);
    tm_relinquish();
  }
  __syncthreads();
  const uint32_t base = s_base[0];
  assert_base_zero(base);
  const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&s_bar[warp]);
  if (lane == 0) mbar_init(bar, 1);

  uint32_t z[32] = {};
  st_32x32b_x32(tm_addr(base, (uint32_t)(warp * 32), 0), z);
  tm_wait_st();
  tm_fence_before();
  __syncthreads();
  tm_fence_after();

  constexpr uint32_t footprint = (uint32_t)(D * 8);
  constexpr uint32_t npos = 512u / footprint;
  uint32_t phase = 0, pos = (uint32_t)warp & (npos - 1u);
  const uint32_t qbase = (uint32_t)(warp * 32);
  uint64_t t0 = tm_clock64();
  #pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    const uint32_t col0 = pos * footprint;
    if (lane == 0) {
      #pragma unroll
      for (int j = 0; j < D; ++j)
        shift_down(tm_addr(base, qbase, col0 + (uint32_t)(j * 8)));
      shift_commit(bar);
    }
    mbar_wait(bar, phase); phase ^= 1;
    tm_fence_after();
    pos = (pos + 1u) & (npos - 1u);
  }
  uint64_t t1 = tm_clock64();

  uint32_t v[1];
  ld_32x32b_x1(tm_addr(base, qbase, 0), v);
  tm_wait_ld();
  const size_t wi = (size_t)blockIdx.x * MAX_WARPS + (size_t)warp;
  sinks[wi * 32u + (size_t)lane] = v[0] ^ pos;
  if (lane == 0) tele[wi] = {t0, t1, v[0] ^ pos, base};
  tm_fence_before();
  __syncthreads();
  if (warp == 0) tm_dealloc(base, NCOLS);
}

static const char* visible_gpu() {
  const char* e = getenv("CUDA_VISIBLE_DEVICES");
  return e ? e : "";
}
static void require_gpu() {
  const char* want = getenv("RECEM_REQUIRE_GPU");
  if (want && *want) {
    if (strcmp(visible_gpu(), want) != 0) {
      fprintf(stderr, "REFUSING: RECEM_REQUIRE_GPU=%s but CUDA_VISIBLE_DEVICES='%s'\n",
              want, visible_gpu());
      exit(9);
    }
    return;
  }
  fprintf(stderr, "NOTE: running on CUDA_VISIBLE_DEVICES='%s'; the reported figures were "
                  "taken on a dedicated GPU. Set RECEM_REQUIRE_GPU=<N> to pin.\n",
          visible_gpu());
}
static double median(std::vector<double> x) {
  std::sort(x.begin(), x.end());
  const size_t n = x.size();
  return n & 1u ? x[n / 2] : 0.5 * (x[n / 2 - 1] + x[n / 2]);
}
static double cv_pct(const std::vector<double>& x) {
  double m = 0.0;
  for (double v : x) m += v;
  m /= (double)x.size();
  double q = 0.0;
  for (double v : x) q += (v - m) * (v - m);
  return 100.0 * sqrt(q / (double)x.size()) / (m > 0.0 ? m : 1.0);
}

using DualFn = void (*)(uint64_t*, uint32_t*, int, uint32_t);
struct Measure { double med, minimum, cv; int R, n; };
static Measure measure_dual(DualFn fn, uint64_t* d_out, uint32_t* d_sink,
                            double min_batch, int nkeep = 7) {
  int R = 64;
  fn<<<1, 32>>>(d_out, d_sink, R, 0u);
  CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
  uint64_t h[3];
  CK(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost));
  double b = ((double)h[1] - (double)h[0]) / (2.0 * R);
  if (b < min_batch) b = min_batch;
  R = (int)std::min(std::max((long)(1.5e6 / b), 1024L), 4000000L);
  std::vector<double> vals;
  for (int rep = 0; rep < nkeep + 1; ++rep) {
    fn<<<1, 32>>>(d_out, d_sink, R, 0u);
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    CK(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost));
    if (h[2] != 0u) {
      fprintf(stderr, "ALLOC BASE 0x%llx != 0 (TMEM leak)\n",
              (unsigned long long)h[2]);
      exit(3);
    }
    if (rep == 0) continue;
    vals.push_back(((double)h[1] - (double)h[0]) / (2.0 * R));
  }
  return {median(vals), *std::min_element(vals.begin(), vals.end()),
          cv_pct(vals), R, (int)vals.size()};
}

template <int D>
static Measure measure_issue_t(uint64_t* d_out, uint32_t* d_sink) {
  return measure_dual((DualFn)kShiftIssue<D>, d_out, d_sink, 8.0);
}
static Measure measure_issue(int d, uint64_t* o, uint32_t* s) {
  switch (d) {
    case 1: return measure_issue_t<1>(o, s);
    case 2: return measure_issue_t<2>(o, s);
    case 4: return measure_issue_t<4>(o, s);
    case 8: return measure_issue_t<8>(o, s);
    case 16: return measure_issue_t<16>(o, s);
    case 32: return measure_issue_t<32>(o, s);
    default: fprintf(stderr, "unsupported d=%d\n", d); exit(4);
  }
}

static void q1_run(uint32_t t_lane, uint32_t t_col, int nshifts,
                   const char* path) {
  const size_t n = (size_t)Q1_WARPS * 32u * 512u;
  uint32_t* d; CK(cudaMalloc(&d, n * sizeof(uint32_t)));
  kSemantics<<<1, Q1_WARPS * 32>>>(d, t_lane, t_col, nshifts);
  CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
  std::vector<uint32_t> h(n);
  CK(cudaMemcpy(h.data(), d, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  FILE* f = fopen(path, "w");
  if (!f) { perror(path); exit(5); }
  fprintf(f, "reader_warp,reader_wg,quadrant,row,col,observed_hex,seed_hex,decoded_src_row,decoded_src_col\n");
  size_t encoded = 0, changed = 0;
  for (int w = 0; w < Q1_WARPS; ++w) {
    const int q = w & 3;
    for (int l = 0; l < 32; ++l) {
      const int row = q * 32 + l;
      for (int c = 0; c < 512; ++c) {
        const size_t i = ((size_t)w * 32u + (size_t)l) * 512u + (size_t)c;
        const uint32_t v = h[i], seed = enc_rc((uint32_t)row, (uint32_t)c);
        int sr = -1, sc = -1;
        if ((v & 0xffff0000u) == 0xe5000000u) {
          sr = (int)((v >> 9) & 127u); sc = (int)(v & 511u); ++encoded;
        }
        if (v != seed) ++changed;
        fprintf(f, "%d,%d,%d,%d,%d,0x%08x,0x%08x,%d,%d\n",
                w, w >> 2, q, row, c, v, seed, sr, sc);
      }
    }
  }
  fflush(f); fsync(fileno(f)); fclose(f);
  printf("Q1_RAW,path=%s,t_lane=%u,t_col=%u,k=%d,cells=%zu,encoded=%zu,changed=%zu\n",
         path, t_lane, t_col, nshifts, n, encoded, changed);
  printf("Q1_BOUNDARY,w0:");
  const int rows[] = {0,1,30,31};
  const int cols[] = {0,1,7,8,9,503,504,511};
  for (int r : rows) for (int c : cols) {
    size_t i = (size_t)r * 512u + (size_t)c;
    printf(" r%d/c%d=%08x", r, c, h[i]);
  }
  printf("\nQ1_CROSS_W1:");
  for (int r : {32,33,62,63}) for (int c : cols) {
    size_t i = ((size_t)1 * 32u + (size_t)(r - 32)) * 512u + (size_t)c;
    printf(" r%d/c%d=%08x", r, c, h[i]);
  }
  printf("\nQ1_WG2_W4:");
  for (int r : rows) for (int c : cols) {
    size_t i = ((size_t)4 * 32u + (size_t)r) * 512u + (size_t)c;
    printf(" r%d/c%d=%08x", r, c, h[i]);
  }
  printf("\n"); fflush(stdout); fsync(fileno(stdout));
  cudaFree(d);
}

template <int D, int NW>
static void env_configure() {
  CK(cudaFuncSetAttribute(kEnvelope<D, NW>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         BALLAST_BYTES));
}
template <int D, int NW>
static void env_launch(int grid, int iters, Tele* t, uint32_t* s, uint32_t* m) {
  kEnvelope<D, NW><<<grid, NW * 32, BALLAST_BYTES>>>(iters, t, s, m);
}
template <int D, int NW>
static int env_regs() {
  cudaFuncAttributes a{}; CK(cudaFuncGetAttributes(&a, kEnvelope<D, NW>));
  return a.numRegs;
}

struct EnvSummary {
  double rate_med, rate_min, rate_max, warp_mean, cycles_med, cv;
  int covered, regs;
};
template <int D, int NW>
static EnvSummary envelope_run_t(int grid, int iters, int reps,
                                 double bytes_per_shift) {
  env_configure<D, NW>();
  Tele* dt; uint32_t *ds, *dm;
  CK(cudaMalloc(&dt, (size_t)grid * MAX_WARPS * sizeof(Tele)));
  CK(cudaMalloc(&ds, (size_t)grid * MAX_WARPS * 32u * sizeof(uint32_t)));
  CK(cudaMalloc(&dm, (size_t)grid * sizeof(uint32_t)));
  env_launch<D, NW>(grid, std::max(1, iters / 100), dt, ds, dm);
  CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
  std::vector<Tele> ht((size_t)grid * MAX_WARPS);
  std::vector<uint32_t> hm(grid);
  std::vector<double> rep_med, all_rates, all_warp, rep_cycles;
  int covered = 0;
  for (int rep = 0; rep < reps; ++rep) {
    env_launch<D, NW>(grid, iters, dt, ds, dm);
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    CK(cudaMemcpy(ht.data(), dt, ht.size() * sizeof(Tele), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hm.data(), dm, hm.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    std::vector<uint32_t> u = hm;
    std::sort(u.begin(), u.end());
    covered = (int)(std::unique(u.begin(), u.end()) - u.begin());
    std::vector<double> rr, cc;
    const double block_bytes = (double)NW * (double)iters * (double)D * bytes_per_shift;
    const double warp_bytes = (double)iters * (double)D * bytes_per_shift;
    for (int b = 0; b < grid; ++b) {
      uint64_t mn = ~0ull, mx = 0;
      for (int w = 0; w < NW; ++w) {
        const Tele& x = ht[(size_t)b * MAX_WARPS + (size_t)w];
        mn = std::min(mn, x.t0); mx = std::max(mx, x.t1);
        if (x.t1 > x.t0) all_warp.push_back(warp_bytes / (double)(x.t1 - x.t0));
        if (x.base != 0u) {
          fprintf(stderr, "envelope block %d warp %d base=%u (leak)\n", b, w, x.base);
          exit(3);
        }
      }
      if (mx <= mn) continue;
      const double cyc = (double)(mx - mn);
      rr.push_back(block_bytes / cyc); cc.push_back(cyc);
      all_rates.push_back(block_bytes / cyc);
    }
    rep_med.push_back(median(rr)); rep_cycles.push_back(median(cc));
    printf("ENV_REP,nw=%d,d=%d,rep=%d,rate_BcySM=%.6f,env_cycles=%.1f,covered=%d\n",
           NW, D, rep, rep_med.back(), rep_cycles.back(), covered);
  }
  std::sort(all_rates.begin(), all_rates.end());
  double wm = 0.0; for (double v : all_warp) wm += v;
  wm /= (double)all_warp.size();
  EnvSummary x{median(rep_med), all_rates.front(), all_rates.back(), wm,
               median(rep_cycles), cv_pct(rep_med), covered, env_regs<D, NW>()};
  cudaFree(dt); cudaFree(ds); cudaFree(dm);
  return x;
}

static EnvSummary envelope_run(int nw, int d, int grid, int iters, int reps,
                               double bps) {
#define DISP(D) if (d == D && nw == 1) return envelope_run_t<D,1>(grid,iters,reps,bps); \
                if (d == D && nw == 4) return envelope_run_t<D,4>(grid,iters,reps,bps)
  DISP(1); DISP(2); DISP(4); DISP(8); DISP(16); DISP(32);
#undef DISP
  fprintf(stderr, "unsupported envelope nw=%d d=%d\n", nw, d); exit(4);
}

template <int D, int NW>
static void envelope_count_t(int grid, int iters) {
  env_configure<D, NW>();
  Tele* dt; uint32_t *ds, *dm;
  CK(cudaMalloc(&dt, (size_t)grid * MAX_WARPS * sizeof(Tele)));
  CK(cudaMalloc(&ds, (size_t)grid * MAX_WARPS * 32u * sizeof(uint32_t)));
  CK(cudaMalloc(&dm, (size_t)grid * sizeof(uint32_t)));
  env_launch<D, NW>(grid, iters, dt, ds, dm);
  CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
  std::vector<Tele> ht((size_t)grid * MAX_WARPS);
  CK(cudaMemcpy(ht.data(), dt, ht.size() * sizeof(Tele), cudaMemcpyDeviceToHost));
  for (int b = 0; b < grid; ++b) for (int w = 0; w < NW; ++w) {
    if (ht[(size_t)b * MAX_WARPS + (size_t)w].base != 0u) {
      fprintf(stderr, "count envelope block %d warp %d base != 0\n", b, w);
      exit(3);
    }
  }
  cudaFree(dt); cudaFree(ds); cudaFree(dm);
}
static void envelope_count(int nw, int d, int grid, int iters) {
#define DISP(D) if (d == D && nw == 1) { envelope_count_t<D,1>(grid,iters); return; } \
                if (d == D && nw == 4) { envelope_count_t<D,4>(grid,iters); return; }
  DISP(1); DISP(2); DISP(4); DISP(8); DISP(16); DISP(32);
#undef DISP
  fprintf(stderr, "unsupported envelope count nw=%d d=%d\n", nw, d); exit(4);
}

static void usage(const char* a0) {
  fprintf(stderr,
    "usage:\n"
    "  %s q1 <t_lane> <t_col> <k> <raw.csv>\n"
    "  %s q1_count <t_lane> <t_col> <k>\n"
    "  %s completion <variant 0..3> <trials>\n"
    "  %s issue_model <mode 0..2> <R>\n"
    "  %s measure_anchor | measure_chain | measure_issue <d>\n"
    "  %s measure_envelope <nw 1|4> <d> <iters> <reps> <bytes_per_shift>\n"
    "  %s count_dual <anchor|chain|issue> <d> <R>\n"
    "  %s count_envelope <nw> <d> <grid> <iters>\n", a0,a0,a0,a0,a0,a0,a0,a0);
}

int main(int argc, char** argv) {
  require_gpu();
  if (argc < 2) { usage(argv[0]); return 1; }
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("SHIFT_BENCH,mode=%s,gpu_visible=%s,name=%s,sm=%d\n",
         argv[1], visible_gpu(), p.name, p.multiProcessorCount);

  const char* mode = argv[1];
  if (!strcmp(mode, "q1")) {
    if (argc != 6) { usage(argv[0]); return 1; }
    q1_run((uint32_t)strtoul(argv[2],nullptr,0),
           (uint32_t)strtoul(argv[3],nullptr,0), atoi(argv[4]), argv[5]);
    return 0;
  }
  if (!strcmp(mode, "q1_count")) {
    if (argc != 5) { usage(argv[0]); return 1; }
    const uint32_t tl=(uint32_t)strtoul(argv[2],nullptr,0);
    const uint32_t tc=(uint32_t)strtoul(argv[3],nullptr,0);
    const int k=atoi(argv[4]);
    uint32_t* d; CK(cudaMalloc(&d,(size_t)Q1_WARPS*32u*512u*4u));
    kSemantics<<<1,Q1_WARPS*32>>>(d,tl,tc,k);
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError()); cudaFree(d); return 0;
  }
  if (!strcmp(mode, "completion")) {
    if (argc != 4) { usage(argv[0]); return 1; }
    const int v=atoi(argv[2]), n=atoi(argv[3]);
    uint32_t* d; CK(cudaMalloc(&d,(size_t)n*32u*4u));
    kCompletion<<<1,32>>>(d,n,v); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    std::vector<uint32_t> h((size_t)n*32u); CK(cudaMemcpy(h.data(),d,h.size()*4u,cudaMemcpyDeviceToHost));
    int good=0, stale=0, other=0;
    for(int t=0;t<n;++t){ uint32_t got=h[(size_t)t*32u+1u];
      uint32_t want=enc_rc(2u,(uint32_t)(t&511));
      uint32_t old =enc_rc(1u,(uint32_t)(t&511));
      if(got==want)++good; else if(got==old)++stale; else ++other;
      if(t<16) printf("COMP_CELL,variant=%d,t=%d,row1=0x%08x,want=0x%08x,old=0x%08x\n",v,t,got,want,old);
    }
    printf("COMP_SUMMARY,variant=%d,trials=%d,shifted=%d,stale=%d,other=%d\n",v,n,good,stale,other);
    cudaFree(d); return 0;
  }
  if (!strcmp(mode, "issue_model")) {
    if (argc != 4) { usage(argv[0]); return 1; }
    uint32_t* d; CK(cudaMalloc(&d,32u*4u));
    kIssueModel<<<1,32>>>(d,atoi(argv[3]),atoi(argv[2]));
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError()); cudaFree(d); return 0;
  }

  uint64_t* d_out; uint32_t* d_sink;
  CK(cudaMalloc(&d_out,3u*sizeof(uint64_t))); CK(cudaMalloc(&d_sink,32u*4u));
  if (!strcmp(mode, "measure_anchor")) {
    Measure m=measure_dual((DualFn)kLdAnchor,d_out,d_sink,1.0);
    printf("MEASURE,kind=ld_anchor,value_cy=%.6f,min=%.6f,cv_pct=%.4f,R=%d,n=%d\n",m.med,m.minimum,m.cv,m.R,m.n);
  } else if (!strcmp(mode, "measure_chain")) {
    Measure m=measure_dual((DualFn)kShiftChain,d_out,d_sink,40.0);
    printf("MEASURE,kind=shift_chain_raw,value_cy=%.6f,min=%.6f,cv_pct=%.4f,R=%d,n=%d\n",m.med,m.minimum,m.cv,m.R,m.n);
  } else if (!strcmp(mode, "measure_issue")) {
    if(argc!=3){usage(argv[0]);return 1;} int d=atoi(argv[2]); Measure m=measure_issue(d,d_out,d_sink);
    printf("MEASURE,kind=shift_issue_batch,d=%d,value_cy=%.6f,per_shift=%.6f,min=%.6f,cv_pct=%.4f,R=%d,n=%d\n",d,m.med,m.med/d,m.minimum,m.cv,m.R,m.n);
  } else if (!strcmp(mode, "measure_envelope")) {
    if(argc!=7){usage(argv[0]);return 1;} int nw=atoi(argv[2]),d=atoi(argv[3]),iters=atoi(argv[4]),reps=atoi(argv[5]); double bps=atof(argv[6]);
    EnvSummary e=envelope_run(nw,d,p.multiProcessorCount,iters,reps,bps);
    printf("ENVELOPE,nw=%d,d=%d,iters=%d,reps=%d,bytes_shift=%.1f,rate_BcySM=%.6f,min=%.6f,max=%.6f,per_warp_diag=%.6f,env_cycles=%.1f,cv_pct=%.4f,covered=%d,regs=%d\n",nw,d,iters,reps,bps,e.rate_med,e.rate_min,e.rate_max,e.warp_mean,e.cycles_med,e.cv,e.covered,e.regs);
  } else if (!strcmp(mode, "count_dual")) {
    if(argc!=5){usage(argv[0]);return 1;} const char* k=argv[2]; int d=atoi(argv[3]),R=atoi(argv[4]);
    if(!strcmp(k,"anchor")) kLdAnchor<<<1,32>>>(d_out,d_sink,R,0u);
    else if(!strcmp(k,"chain")) kShiftChain<<<1,32>>>(d_out,d_sink,R,0u);
    else {
#define IDISP(D) if(d==D) kShiftIssue<D><<<1,32>>>(d_out,d_sink,R,0u)
      IDISP(1); else IDISP(2); else IDISP(4); else IDISP(8); else IDISP(16); else IDISP(32); else {fprintf(stderr,"bad d\n");return 4;}
#undef IDISP
    }
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    uint64_t h[3]; CK(cudaMemcpy(h,d_out,sizeof(h),cudaMemcpyDeviceToHost));
    if(h[2]!=0u){fprintf(stderr,"count dual base 0x%llx != 0\n",(unsigned long long)h[2]);return 3;}
  } else if (!strcmp(mode, "count_envelope")) {
    if(argc!=6){usage(argv[0]);return 1;} envelope_count(atoi(argv[2]),atoi(argv[3]),atoi(argv[4]),atoi(argv[5]));
  } else { usage(argv[0]); return 1; }
  cudaFree(d_out); cudaFree(d_sink); return 0;
}
