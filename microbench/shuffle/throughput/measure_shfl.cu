// Warp shuffle throughput: shuffles per cycle per SM against warps per SM and
// independent chains per thread.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)

#ifndef UNROLL
#define UNROLL 8
#endif
#ifndef BALLAST_BYTES
#define BALLAST_BYTES (120 * 1024)
#endif

static const int GRID = 148;
static const double TARGET_CY = 1.0e8;
static const int WLIST[4] = {1, 2, 4, 8};
static const int CLIST[6] = {1, 2, 4, 8, 16, 32};

__device__ __forceinline__ unsigned smid_() {
  unsigned s; asm("mov.u32 %0, %%smid;" : "=r"(s)); return s;
}

__host__ __device__ __forceinline__ unsigned sinit(unsigned w, unsigned l, unsigned c, unsigned seed) {
  return (w * 0x9E3779B9u) ^ (l * 2654435761u) ^ (c * 40503u) ^ seed;
}

template <int C>
__global__ void __launch_bounds__(256, 1)
kshfl(int nsteps, unsigned seed, unsigned long long* d_tel, unsigned* d_sink, unsigned* d_smid)
{
  extern __shared__ unsigned ballast[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nw = (int)(blockDim.x >> 5);
  if (tid == 0) ballast[0] = seed;
  __syncthreads();

  int sl[C];
  unsigned v[C];
  #pragma unroll
  for (int c = 0; c < C; ++c) {
    sl[c] = (lane + 2 * c + 1) & 31;
    v[c]  = sinit((unsigned)warp, (unsigned)lane, (unsigned)c, seed);
  }

  long long t0 = clock64();
  #pragma unroll 1
  for (int it = 0; it < nsteps; it += UNROLL) {
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      #pragma unroll
      for (int c = 0; c < C; ++c)
        v[c] = __shfl_sync(0xffffffffu, v[c], sl[c]);
    }
  }
  long long t1 = clock64();

  unsigned x = 0;
  #pragma unroll
  for (int c = 0; c < C; ++c) x ^= v[c];
  d_sink[(size_t)blockIdx.x * blockDim.x + tid] = x;
  if (lane == 0) {
    unsigned long long* t3 = d_tel + ((size_t)blockIdx.x * nw + warp) * 3;
    t3[0] = (unsigned long long)t0;
    t3[1] = (unsigned long long)t1;
    t3[2] = (unsigned long long)nsteps * (unsigned long long)C;
  }
  if (tid == 0) d_smid[blockIdx.x] = smid_();
}

static unsigned modelSink(int C, long long nsteps, int warp, int lane, unsigned seed) {
  unsigned x = 0;
  for (int c = 0; c < C; ++c) {
    unsigned long long rot = (unsigned long long)(2 * c + 1);
    unsigned srcLane = (unsigned)(((unsigned long long)lane + (unsigned long long)nsteps * rot) & 31ull);
    x ^= sinit((unsigned)warp, srcLane, (unsigned)c, seed);
  }
  return x;
}

struct Dev { unsigned long long* tel; unsigned* sink; unsigned* smid; };
static Dev g_d;

static void launchK(int C, int W, int nsteps, unsigned seed) {
  dim3 g(GRID), b(32 * W);
  switch (C) {
    case 1:  kshfl<1> <<<g, b, BALLAST_BYTES>>>(nsteps, seed, g_d.tel, g_d.sink, g_d.smid); break;
    case 2:  kshfl<2> <<<g, b, BALLAST_BYTES>>>(nsteps, seed, g_d.tel, g_d.sink, g_d.smid); break;
    case 4:  kshfl<4> <<<g, b, BALLAST_BYTES>>>(nsteps, seed, g_d.tel, g_d.sink, g_d.smid); break;
    case 8:  kshfl<8> <<<g, b, BALLAST_BYTES>>>(nsteps, seed, g_d.tel, g_d.sink, g_d.smid); break;
    case 16: kshfl<16><<<g, b, BALLAST_BYTES>>>(nsteps, seed, g_d.tel, g_d.sink, g_d.smid); break;
    case 32: kshfl<32><<<g, b, BALLAST_BYTES>>>(nsteps, seed, g_d.tel, g_d.sink, g_d.smid); break;
    default: fprintf(stderr, "bad C %d\n", C); exit(1);
  }
}

static void devInit() {
  CK(cudaMalloc(&g_d.tel,  (size_t)GRID * 8 * 3 * sizeof(unsigned long long)));
  CK(cudaMalloc(&g_d.sink, (size_t)GRID * 256 * sizeof(unsigned)));
  CK(cudaMalloc(&g_d.smid, GRID * sizeof(unsigned)));
  CK(cudaFuncSetAttribute(kshfl<1>,  cudaFuncAttributeMaxDynamicSharedMemorySize, BALLAST_BYTES));
  CK(cudaFuncSetAttribute(kshfl<2>,  cudaFuncAttributeMaxDynamicSharedMemorySize, BALLAST_BYTES));
  CK(cudaFuncSetAttribute(kshfl<4>,  cudaFuncAttributeMaxDynamicSharedMemorySize, BALLAST_BYTES));
  CK(cudaFuncSetAttribute(kshfl<8>,  cudaFuncAttributeMaxDynamicSharedMemorySize, BALLAST_BYTES));
  CK(cudaFuncSetAttribute(kshfl<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, BALLAST_BYTES));
  CK(cudaFuncSetAttribute(kshfl<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, BALLAST_BYTES));
  for (int C : CLIST) for (int W : WLIST) {
    int occ = -1;
    switch (C) {
      case 1:  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kshfl<1>,  32 * W, BALLAST_BYTES)); break;
      case 2:  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kshfl<2>,  32 * W, BALLAST_BYTES)); break;
      case 4:  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kshfl<4>,  32 * W, BALLAST_BYTES)); break;
      case 8:  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kshfl<8>,  32 * W, BALLAST_BYTES)); break;
      case 16: CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kshfl<16>, 32 * W, BALLAST_BYTES)); break;
      case 32: CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kshfl<32>, 32 * W, BALLAST_BYTES)); break;
    }
    if (occ != 1) { fprintf(stderr, "OCCUPANCY %d != 1 at C=%d W=%d - ballast broken\n", occ, C, W); exit(3); }
  }
}

struct RepOut {
  double span_med, span_max;
  double wpc_med;
  double wall_ms;
  bool sinks_ok;
  int bad_threads;
};

static RepOut runOnce(int C, int W, int nsteps, unsigned seed, bool checkSinks) {
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  CK(cudaEventRecord(e0));
  launchK(C, W, nsteps, seed);
  CK(cudaEventRecord(e1));
  CK(cudaEventSynchronize(e1));
  CK(cudaGetLastError());
  float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
  CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));

  std::vector<unsigned long long> tel((size_t)GRID * W * 3);
  CK(cudaMemcpy(tel.data(), g_d.tel, tel.size() * 8, cudaMemcpyDeviceToHost));

  RepOut R{}; R.wall_ms = ms; R.sinks_ok = true; R.bad_threads = 0;
  std::vector<double> spans; spans.reserve(GRID);
  std::vector<double> wrates; wrates.reserve((size_t)GRID * W);
  const double opsw = (double)nsteps * C;
  for (int cta = 0; cta < GRID; ++cta) {
    unsigned long long lo = ~0ull, hi = 0;
    for (int w = 0; w < W; ++w) {
      const unsigned long long* t3 = &tel[((size_t)cta * W + w) * 3];
      lo = std::min(lo, t3[0]); hi = std::max(hi, t3[1]);
      double dw = (double)(t3[1] - t3[0]);
      if (dw > 0) wrates.push_back(opsw / dw);
      if (t3[2] != (unsigned long long)nsteps * (unsigned long long)C) {
        fprintf(stderr, "tel ops mismatch cta%d w%d\n", cta, w); exit(3);
      }
    }
    spans.push_back((double)(hi - lo));
  }
  std::sort(spans.begin(), spans.end());
  std::sort(wrates.begin(), wrates.end());
  R.span_med = spans[spans.size() / 2];
  R.span_max = spans.back();
  R.wpc_med  = wrates[wrates.size() / 2];

  if (checkSinks) {
    std::vector<unsigned> snk((size_t)GRID * 32 * W);
    CK(cudaMemcpy(snk.data(), g_d.sink, snk.size() * 4, cudaMemcpyDeviceToHost));
    for (int cta = 0; cta < GRID; ++cta)
      for (int w = 0; w < W; ++w)
        for (int l = 0; l < 32; ++l) {
          unsigned got = snk[(size_t)cta * (32 * W) + w * 32 + l];
          unsigned exp = modelSink(C, nsteps, w, l, seed);
          if (got != exp) {
            if (R.bad_threads == 0)
              fprintf(stderr, "SINK MISMATCH C=%d W=%d cta%d w%d l%d: got %08x exp %08x\n",
                      C, W, cta, w, l, got, exp);
            R.sinks_ok = false; R.bad_threads++;
          }
        }
  }
  return R;
}

static int roundUnroll(double x) {
  long n = (long)(x / UNROLL + 0.5); if (n < 16) n = 16;
  if (n > 200000000L) n = 200000000L;
  return (int)(n * UNROLL);
}

static int calib(int C, int W) {
  int it = 1 << 15;
  for (int pass = 0; pass < 2; ++pass) {
    RepOut R = runOnce(C, W, it, 0xC0FFEEu + pass, false);
    it = roundUnroll((double)it * (TARGET_CY / std::max(R.span_med, 1.0)));
  }
  return it;
}

struct Row {
  int W, C, nsteps;
  double span_med, span_max, wall_ms, ipc_sm, ipc_warp, ipc_wall, mhz;
  bool ok;
};

static Row measure(int C, int W, int nsteps, int reps) {
  std::vector<double> vs, vsx, vw, vwp;
  bool ok = true;
  for (int r = -1; r < reps; ++r) {
    RepOut R = runOnce(C, W, nsteps, 0x1234567u + 977u * (unsigned)(r + 1), r >= 0);
    if (r < 0) continue;
    if (!R.sinks_ok) ok = false;
    vs.push_back(R.span_med); vsx.push_back(R.span_max);
    vw.push_back(R.wall_ms);  vwp.push_back(R.wpc_med);
  }
  auto med = [](std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  Row o{};
  o.W = W; o.C = C; o.nsteps = nsteps;
  o.span_med = med(vs); o.span_max = med(vsx); o.wall_ms = med(vw);
  double insts = (double)W * C * nsteps;
  o.ipc_sm   = insts / o.span_med;
  o.ipc_warp = med(vwp);
  o.ipc_wall = insts / (o.wall_ms * 1e-3 * 2.032e9);
  o.mhz      = o.span_med / (o.wall_ms * 1e3);
  o.ok = ok;
  printf("W=%d C=%2d nsteps=%9d : span=%12.0f cy (max %12.0f)  wall=%8.3f ms (impl %4.0f MHz)"
         "  inst/cy/SM=%.4f  inst/cy/warp=%.4f  wall-shadow=%.4f  sinks %s\n",
         W, C, nsteps, o.span_med, o.span_max, o.wall_ms, o.mhz,
         o.ipc_sm, o.ipc_warp, o.ipc_wall, ok ? "PASS" : "FAIL");
  fflush(stdout);
  return o;
}

static const char* gpuStr() { const char* e = getenv("CUDA_VISIBLE_DEVICES"); return e ? e : "?"; }

int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "smid";
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("=== shfl throughput ladder (%s) on %s, %d SMs, CUDA_VISIBLE_DEVICES=%s, UNROLL=%d, ballast=%d KB ===\n",
         mode, p.name, p.multiProcessorCount, gpuStr(), UNROLL, BALLAST_BYTES / 1024);
  if (p.multiProcessorCount != GRID) { fprintf(stderr, "SM count %d != %d\n", p.multiProcessorCount, GRID); return 1; }
  devInit();
  printf("occupancy assert passed: 1 CTA/SM for all 16 (C,W) configs\n");

  if (!strcmp(mode, "smid")) {
    int fail = 0;
    for (int W : WLIST) {
      CK(cudaMemset(g_d.smid, 0xFF, GRID * 4));
      RepOut R = runOnce(8, W, 8 * UNROLL * 125, 0xABCDu, true);
      std::vector<unsigned> sm(GRID);
      CK(cudaMemcpy(sm.data(), g_d.smid, GRID * 4, cudaMemcpyDeviceToHost));
      std::vector<int> cnt(GRID, 0);
      for (int c = 0; c < GRID; ++c) if (sm[c] < (unsigned)GRID) cnt[sm[c]]++;
      int ones = 0, more = 0, zero = 0;
      for (int s = 0; s < GRID; ++s) { if (cnt[s] == 1) ones++; else if (cnt[s] > 1) more++; else zero++; }
      printf("W=%d smid histogram: %d SMs x exactly 1 CTA, %d with >1, %d with 0 (need 148/0/0)  sinks %s\n",
             W, ones, more, zero, R.sinks_ok ? "PASS" : "FAIL");
      if (ones != GRID || !R.sinks_ok) fail = 1;
    }
    return fail;
  }

  if (!strcmp(mode, "verify")) {
    int nfail = 0;
    for (int C : CLIST) for (int W : WLIST) {
      int ns = UNROLL * 1000;
      RepOut R = runOnce(C, W, ns, 0xBEEF01u, true);
      printf("verify C=%2d W=%d nsteps=%d : %s (%d bad)\n", C, W, ns,
             R.sinks_ok ? "PASS" : "FAIL", R.bad_threads);
      if (!R.sinks_ok) nfail++;
    }
    for (int i = 0; i < 2; ++i) {
      int W = (i == 0) ? 1 : 8, C = 8;
      int ns = UNROLL * 1000001;
      RepOut R = runOnce(C, W, ns, 0xBEEF02u + i, true);
      printf("verify-deep C=%2d W=%d nsteps=%d : %s (%d bad)\n", C, W, ns,
             R.sinks_ok ? "PASS" : "FAIL", R.bad_threads);
      if (!R.sinks_ok) nfail++;
    }
    printf(nfail ? "VERIFY FAIL (%d configs)\n" : "VERIFY PASS (16 configs + 2 deep, bit-exact, all threads x 148 CTAs)\n", nfail);
    return nfail ? 1 : 0;
  }

  if (!strcmp(mode, "ev")) {
    printf("-- EV point W=1 C=8 (expected 0.4-0.6 inst/cy/SM; STOP if <0.2 or >1.2) --\n");
    int it = calib(8, 1);
    Row r1 = measure(8, 1, it, 5);
    const char* v1 = (r1.ipc_sm < 0.2 || r1.ipc_sm > 1.2) ? "*** STOP: >2x off EV band - attribute before sweeping ***"
                     : (r1.ipc_sm >= 0.4 && r1.ipc_sm <= 0.6) ? "WITHIN EV band" : "outside band but <2x (note & proceed)";
    printf("EV verdict: %.4f inst/cy/SM - %s\n", r1.ipc_sm, v1);
    printf("-- anchors (copipe calib: W=4,C=8 -> 0.874; W=8,C=8 -> 0.998) --\n");
    int i4 = calib(8, 4); Row r4 = measure(8, 4, i4, 5);
    int i8 = calib(8, 8); Row r8 = measure(8, 8, i8, 5);
    printf("anchor W=4: %.4f vs 0.874 (%+.1f%%)   anchor W=8: %.4f vs 0.998 (%+.1f%%)\n",
           r4.ipc_sm, 100.0 * (r4.ipc_sm - 0.874) / 0.874,
           r8.ipc_sm, 100.0 * (r8.ipc_sm - 0.998) / 0.998);
    return (r1.ok && r4.ok && r8.ok) ? 0 : 1;
  }

  if (!strcmp(mode, "once")) {
    if (argc < 5) { fprintf(stderr, "once <W> <C> <nsteps> [seed]\n"); return 1; }
    int W = atoi(argv[2]), C = atoi(argv[3]), ns = atoi(argv[4]);
    unsigned seed = argc > 5 ? (unsigned)strtoul(argv[5], 0, 0) : 0x51DEu;
    if (W < 1 || W > 8 || ns % UNROLL) { fprintf(stderr, "need 1<=W<=8, nsteps %% UNROLL(%d)==0\n", UNROLL); return 1; }
    RepOut R = runOnce(C, W, ns, seed, true);
    double insts = (double)W * C * ns;
    printf("once W=%d C=%d nsteps=%d : span=%.0f cy  inst/cy/SM=%.4f  sinks %s\n",
           W, C, ns, R.span_med, insts / R.span_med, R.sinks_ok ? "PASS" : "FAIL");
    {
      std::vector<unsigned long long> tel((size_t)GRID * W * 3);
      CK(cudaMemcpy(tel.data(), g_d.tel, tel.size() * 8, cudaMemcpyDeviceToHost));
      printf("per-warp-slot inst/cy (median over 148 CTAs):");
      for (int w = 0; w < W; ++w) {
        std::vector<double> r;
        for (int cta = 0; cta < GRID; ++cta) {
          const unsigned long long* t3 = &tel[((size_t)cta * W + w) * 3];
          r.push_back((double)C * ns / (double)(t3[1] - t3[0]));
        }
        std::sort(r.begin(), r.end());
        printf("  w%d(SMSP%d)=%.4f", w, w & 3, r[r.size() / 2]);
      }
      printf("\n");
    }
    printf("expected executed SHFL warp-insts (this launch, whole GPU) = %lld\n",
           (long long)GRID * W * C * ns);
    return R.sinks_ok ? 0 : 1;
  }

  if (!strcmp(mode, "sweep")) {
    const char* csvPath = argc > 2 ? argv[2] : "results.csv";
    FILE* f = fopen(csvPath, "a");
    if (!f) { fprintf(stderr, "cannot open %s\n", csvPath); return 1; }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)
      fprintf(f, "W,C,unroll,nsteps,reps,span_cy_med,span_cy_max,wall_ms,mhz_impl,"
                 "ipc_sm,ipc_warp,ipc_wall_shadow,bcy_equiv_128B,gpu,sinks\n");
    std::vector<Row> rows;
    for (int W : WLIST) for (int C : CLIST) {
      int it = calib(C, W);
      Row o = measure(C, W, it, 5);
      rows.push_back(o);
      fprintf(f, "%d,%d,%d,%d,5,%.0f,%.0f,%.4f,%.0f,%.4f,%.4f,%.4f,%.1f,%s,%s\n",
              o.W, o.C, UNROLL, o.nsteps, o.span_med, o.span_max, o.wall_ms, o.mhz,
              o.ipc_sm, o.ipc_warp, o.ipc_wall, o.ipc_sm * 128.0, gpuStr(),
              o.ok ? "PASS" : "FAIL");
      fflush(f);
    }
    fclose(f);
    printf("\n== W x C grid, SHFL-inst/cy/SM (cycle domain, clock64) ==\n      ");
    for (int C : CLIST) printf("   C=%-4d", C);
    printf("\n");
    const int NWL = (int)(sizeof(WLIST) / sizeof(WLIST[0]));
    const int NCL = (int)(sizeof(CLIST) / sizeof(CLIST[0]));
    for (int wi = 0; wi < NWL; ++wi) {
      printf("W=%d : ", WLIST[wi]);
      for (int ci = 0; ci < NCL; ++ci) printf("  %6.3f ", rows[wi * NCL + ci].ipc_sm);
      printf("\n");
    }
    bool all_ok = true; for (auto& r : rows) all_ok &= r.ok;
    printf("CSV appended: %s   sinks %s\n", csvPath, all_ok ? "ALL PASS" : "FAILURES PRESENT");
    return all_ok ? 0 : 1;
  }

  fprintf(stderr, "unknown mode %s\n", mode);
  return 1;
}
