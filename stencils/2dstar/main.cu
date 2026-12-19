// Harness for the 2D star stencil kernel.
// Modes: correctness check against an FP64 CPU reference, impulse test, timing.
// One binary per configuration.
#include "kernel.cuh"
#include <cstring>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <numeric>

#ifdef RECEM_RTZ
#error "RECEM_RTZ is not a knob of the 2D trees: the window depth is derived, RTW = 2*RAD + RTY. Set RECEM_RTY instead."
#endif
#ifdef RECEM_ZSEG
#error "RECEM_ZSEG is the 3D spelling; this tree streams along y. Use RECEM_YSEG."
#endif
#ifdef RECEM_MERGE_Z
#error "RECEM_MERGE_Z was renamed RECEM_PIPELINE_UNROLL with inverted polarity: new value = 1 - old value."
#endif
#ifdef RECEM_LEAD
#error "RECEM_LEAD was renamed RECEM_TMA_DEPTH (same values). The plan and ledger column is still named lead."
#endif
#ifdef RECEM_RING_LAW
#error "RECEM_RING_LAW was removed: the halo ring size is derived. Drop the flag."
#endif
#ifdef RECEM_HALO_RING_LAW
#error "RECEM_HALO_RING_LAW is no longer an input: the halo ring size is derived. Drop the flag."
#endif
#ifdef RECEM_MERGE_Y
#error "RECEM_MERGE_Y was renamed RECEM_PIPELINE_UNROLL with inverted polarity: new value = 1 - old value."
#endif
#ifdef RECEM_SPATIAL_UNROLL
#error "RECEM_SPATIAL_UNROLL was renamed RECEM_PIPELINE_UNROLL (same values)."
#endif
#ifdef RECEM_COMPILER_UNROLL
#error "RECEM_COMPILER_UNROLL was renamed RECEM_PIPELINE_UNROLL (same values)."
#endif
#ifdef RECEM_ROLL_TIER
#error "RECEM_ROLL_TIER was renamed RECEM_TEMPORAL_UNROLL with inverted polarity: new value = 1 - old value."
#endif
#ifdef RECEM_TM_LAYER
#error "RECEM_TM_LAYER was renamed RECEM_PARK_TIERS with a new encoding: TM_LAYER=0 becomes PARK_TIERS=T; TM_LAYER=n>0 keeps its value."
#endif
#ifdef RECEM_TM_DOSE
#error "RECEM_TM_DOSE was renamed RECEM_PARK_TIERS with a new encoding: the number of deepest tiers whose carry is held in TMEM, in [0, T]. TM_DOSE=0 becomes PARK_TIERS=T; TM_DOSE=n>0 keeps its value."
#endif
#ifdef RECEM_ST_JOIN
#error "RECEM_ST_JOIN was removed: tcgen05.st captures its source registers at issue, so no join form is needed. Drop the flag."
#endif
#ifdef RECEM_TM_JOIN
#error "RECEM_TM_JOIN was removed together with RECEM_ST_JOIN. Drop the flag."
#endif
#ifdef RECEM_TM_JOINK
#error "RECEM_TM_JOINK is not a knob of this tree."
#endif
#ifdef RECEM_EXEC
#error "RECEM_EXEC is not a knob of this tree."
#endif
#ifdef RECEM_CASC_SLAB
#error "RECEM_CASC_SLAB is not a knob of this tree. The input queue is sized by RECEM_TMA_DEPTH."
#endif
#ifdef RECEM_CASC_PARK
#error "RECEM_CASC_PARK is not a knob of this tree. Use RECEM_PARK_TIERS."
#endif
#ifdef RECEM_CASC_SPREAD
#error "RECEM_CASC_SPREAD is not a knob of this tree."
#endif
#ifdef RECEM_TILEY
#error "RECEM_TILEY is not a knob of this tree. RECEM_RTY sets the stream advance."
#endif
#ifdef RECEM_PARK_FORM
#error "RECEM_PARK_FORM is not a knob of this tree."
#endif
#ifdef RECEM_PARK_BATCH
#error "RECEM_PARK_BATCH is not a knob of this tree."
#endif
#ifdef RECEM_PARK_SCHED
#error "RECEM_PARK_SCHED is not a knob of this tree."
#endif
#ifdef RECEM_PARK_PAD
#error "RECEM_PARK_PAD is not a knob of this tree."
#endif
#ifdef RECEM_CLAIM_FORM
#error "RECEM_CLAIM_FORM is not a knob of this tree."
#endif
#ifdef RECEM_ALLOW_UNDERCLAIM
#error "RECEM_ALLOW_UNDERCLAIM is not a knob of this tree."
#endif
#ifdef RECEM_XCOMM
#error "RECEM_XCOMM is not a knob of this tree: x neighbours are exchanged by warp shuffle."
#endif

#ifndef RECEM_F64
#define RECEM_F64 0
#endif
#if RECEM_F64
using REAL = double;
static constexpr double GATE = 1e-12;
static const char* GATE_NOTE = "PROVISIONAL fp64 gate";
#else
using REAL = float;
static constexpr double GATE = 1e-5;
static const char* GATE_NOTE = "fp32 project gate";
#endif

#ifndef RECEM_RAD
#define RECEM_RAD 1
#endif
#ifndef RECEM_T
#define RECEM_T 2
#endif
#ifndef RECEM_RTX
#define RECEM_RTX 8
#endif
#ifndef RECEM_RTY
#define RECEM_RTY 8
#endif
#ifndef RECEM_BUF
#define RECEM_BUF 2
#endif
#ifndef RECEM_SCHED
#define RECEM_SCHED 0
#endif
#ifndef RECEM_TMA_DEPTH
#define RECEM_TMA_DEPTH (2 * RECEM_RAD + RECEM_RTY)
#endif
#ifndef RECEM_YSEG
#define RECEM_YSEG 256
#endif
#ifdef RECEM_TM_SHAPE
#error "RECEM_TM_SHAPE was renamed RECEM_TM_SHAPE_NUM (same values: 8, 16 or 32)."
#endif
#ifndef RECEM_TM_SHAPE_NUM
#define RECEM_TM_SHAPE_NUM 32
#endif
#ifndef RECEM_MINCTA
#define RECEM_MINCTA 2
#endif
#ifndef RECEM_NWARP
#define RECEM_NWARP 4
#endif
#ifndef RECEM_FENCE_MODE
#define RECEM_FENCE_MODE 1
#endif
#ifndef RECEM_TEMPORAL_UNROLL
#define RECEM_TEMPORAL_UNROLL 1
#endif
#ifndef RECEM_PIPELINE_UNROLL
#define RECEM_PIPELINE_UNROLL 1
#endif
#ifndef RECEM_OPFORM
#define RECEM_OPFORM 0
#endif
#ifndef RECEM_WARP_HALO
#define RECEM_WARP_HALO 1
#endif
#ifndef RECEM_RING_POISON
#define RECEM_RING_POISON 0
#endif
#ifndef RECEM_SEAM_POISON
#define RECEM_SEAM_POISON 0
#endif
#ifndef RECEM_BUF_POISON
#define RECEM_BUF_POISON 0
#endif
#ifndef RECEM_PARK_ALIAS
#define RECEM_PARK_ALIAS 0
#endif
#ifndef RECEM_PARK_TIERS
#define RECEM_PARK_TIERS RECEM_T
#endif
#ifndef RECEM_PARK_INTERLEAVE
#define RECEM_PARK_INTERLEAVE 0
#endif
#ifndef RECEM_OVL_WIDEMASK
#define RECEM_OVL_WIDEMASK 0
#endif
#ifndef RECEM_ALLOW_TEST_CONTROL
#define RECEM_ALLOW_TEST_CONTROL 0
#endif
#if (RECEM_RING_POISON || RECEM_SEAM_POISON || RECEM_BUF_POISON || RECEM_PARK_ALIAS || RECEM_OVL_WIDEMASK) && !RECEM_ALLOW_TEST_CONTROL
#error "RECEM_RING_POISON, RECEM_SEAM_POISON, RECEM_BUF_POISON, RECEM_PARK_ALIAS, RECEM_OVL_WIDEMASK are TEST-ONLY negative controls: build them only with -DRECEM_ALLOW_TEST_CONTROL=1."
#endif

static constexpr int RAD = RECEM_RAD, TT = RECEM_T, NC = 4 * RECEM_RAD + 1;
using CS = recem::CoeffSet<REAL, RAD>;
using KNOBS = recem::Knobs<RECEM_NWARP, RECEM_FENCE_MODE, RECEM_TEMPORAL_UNROLL, RECEM_PIPELINE_UNROLL,
                         RECEM_OPFORM, RECEM_RING_POISON, RECEM_SEAM_POISON,
                         RECEM_BUF_POISON, RECEM_PARK_ALIAS, RECEM_WARP_HALO, RECEM_OVL_WIDEMASK,
                         RECEM_PARK_TIERS, RECEM_PARK_INTERLEAVE>;
using CFG = recem::Cfg<REAL, RAD, TT, RECEM_RTX, RECEM_RTY, RECEM_BUF, RECEM_SCHED, RECEM_TMA_DEPTH, RECEM_YSEG,
                     RECEM_TM_SHAPE_NUM, RECEM_MINCTA, KNOBS>;
static void launch(const REAL* in, REAL* out, int pitch, int nx, int ny,
                   int pad, cudaStream_t s, const CS& cf) {
  recem::recem_launch<REAL, RAD, TT, RECEM_RTX, RECEM_RTY, RECEM_BUF, RECEM_SCHED, RECEM_TMA_DEPTH, RECEM_YSEG,
                  RECEM_TM_SHAPE_NUM, RECEM_MINCTA, KNOBS>(in, out, pitch, nx, ny, pad, s, cf);
}

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA err %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(2);} } while(0)

static void applyA(const std::vector<double>& in, std::vector<double>& out,
                   int nx, int ny, int pitch, const double* c) {
  #pragma omp parallel for schedule(static)
  for (int y = RAD; y < ny - RAD; ++y) {
    const long row = (long)y * pitch;
    for (int x = RAD; x < nx - RAD; ++x) {
      double a = c[0] * in[row + x];
      for (int d = 1; d <= RAD; ++d) {
        const int b = 4 * (d - 1) + 1;
        a += c[b + 0] * in[row + x - d];
        a += c[b + 1] * in[row + x + d];
        a += c[b + 2] * in[row - (long)d * pitch + x];
        a += c[b + 3] * in[row + (long)d * pitch + x];
      }
      out[row + x] = a;
    }
  }
}

namespace gpu_oracle {
__global__ __launch_bounds__(256) void step_naive(const double* __restrict__ in,
                                                  double* __restrict__ out,
                                                  int nx, int ny, int pitch,
                                                  const double* __restrict__ c) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= pitch || y >= ny) return;
  const long i = (long)y * pitch + x;
  if (x < RAD || x >= nx - RAD || y < RAD || y >= ny - RAD) { out[i] = 0.0; return; }
  double a = __dmul_rn(c[0], in[i]);
  for (int d = 1; d <= RAD; ++d) {
    const int b = 4 * (d - 1) + 1;
    a = __dadd_rn(a, __dmul_rn(c[b + 0], in[i - d]));
    a = __dadd_rn(a, __dmul_rn(c[b + 1], in[i + d]));
    a = __dadd_rn(a, __dmul_rn(c[b + 2], in[i - (long)d * pitch]));
    a = __dadd_rn(a, __dmul_rn(c[b + 3], in[i + (long)d * pitch]));
  }
  out[i] = a;
}
}

static void applyA_gpu(const std::vector<double>& h_in, std::vector<double>& h_out,
                       int nx, int ny, int pitch, const double* c, int T) {
  const long N = (long)pitch * (long)ny;
  double *a = nullptr, *b = nullptr, *dc = nullptr;
  CK(cudaMalloc(&a, N * sizeof(double)));
  CK(cudaMalloc(&b, N * sizeof(double)));
  CK(cudaMalloc(&dc, NC * sizeof(double)));
  CK(cudaMemcpy(a, h_in.data(), N * sizeof(double), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dc, c, NC * sizeof(double), cudaMemcpyHostToDevice));
  const dim3 blk(64, 4);
  const dim3 grd((unsigned)((pitch + 63) / 64), (unsigned)((ny + 3) / 4));
  for (int t = 0; t < T; ++t) {
    gpu_oracle::step_naive<<<grd, blk>>>(a, b, nx, ny, pitch, dc);
    double* tmp = a; a = b; b = tmp;
  }
  CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
  h_out.assign(N, 0.0);
  CK(cudaMemcpy(h_out.data(), a, N * sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaFree(dc));
}

enum OracleMode { ORACLE_CPU = 0, ORACLE_GPU = 1, ORACLE_BOTH = 2 };
static constexpr double ORACLE_GATE = 1e-12;

static long lgcd(long a, long b) { while (b) { long t = a % b; a = b; b = t; } return a; }

int main(int argc, char** argv) {
  int oracle_mode = ORACLE_GPU;
  {
    const char* env = getenv("TBS_ORACLE");
    const char* sel = env && *env ? env : "gpu";
    std::vector<char*> pos; pos.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
      if (!strncmp(argv[i], "--oracle=", 9)) sel = argv[i] + 9;
      else if (!strncmp(argv[i], "--", 2)) { printf("unknown flag '%s' (expected --oracle=gpu|cpu|both)\n", argv[i]); return 2; }
      else pos.push_back(argv[i]);
    }
    if      (!strcmp(sel, "gpu"))  oracle_mode = ORACLE_GPU;
    else if (!strcmp(sel, "cpu"))  oracle_mode = ORACLE_CPU;
    else if (!strcmp(sel, "both")) oracle_mode = ORACLE_BOTH;
    else { printf("unknown oracle '%s' (expected gpu|cpu|both)\n", sel); return 2; }
    static std::vector<char*> keep; keep.swap(pos);
    argc = (int)keep.size(); argv = keep.data();
  }
  const char* ORACLE_NAME = oracle_mode == ORACLE_GPU ? "gpu" : (oracle_mode == ORACLE_CPU ? "cpu" : "both");

  int nx = argc > 1 ? atoi(argv[1]) : 8192;
  int ny = argc > 2 ? atoi(argv[2]) : 8192;
  const char* mode = argc > 3 ? argv[3] : "check";
  int reps = argc > 4 ? atoi(argv[4]) : 25;
  int Targ = argc > 5 ? atoi(argv[5]) : TT;
  int pad  = argc > 6 ? atoi(argv[6]) : 0;
  const char* cset = argc > 7 ? argv[7] : "asym";
  unsigned cseed = argc > 8 ? (unsigned)strtoul(argv[8], nullptr, 10) : 20260730u;
  unsigned iseed = argc > 9 ? (unsigned)strtoul(argv[9], nullptr, 10) : 12345u;
  int ix_arg = argc > 10 ? atoi(argv[10]) : -1;
  int iy_arg = argc > 11 ? atoi(argv[11]) : -1;

  recem::recem_report<REAL, RAD, TT, RECEM_RTX, RECEM_RTY, RECEM_BUF, RECEM_SCHED, RECEM_TMA_DEPTH, RECEM_YSEG,
                  RECEM_TM_SHAPE_NUM, RECEM_MINCTA, KNOBS>(pad);

  bool ew = (strncmp(mode, "ew", 2) == 0);
  const char* base_mode = ew ? mode + 2 : mode;
  if (ew) {
    const long SXl = CFG::SX, YSl = RECEM_YSEG;
    long kx = std::max(1L, (long)llround((double)nx / (double)SXl));
    int ew_dev = 0, ew_sms = 0;
    cudaGetDevice(&ew_dev);
    cudaDeviceGetAttribute(&ew_sms, cudaDevAttrMultiProcessorCount, ew_dev);
    if (ew_sms <= 0) { printf("CONFIG ERROR: could not query multiProcessorCount for the EW "
                              "derivation; refusing rather than assuming an SM count\n"); return 2; }
    const long NSM = (long)ew_sms;
    long need = NSM / lgcd(kx, NSM);
    long ky0 = std::max(1L, (long)llround((double)ny / (double)YSl));
    long ky = ((ky0 + need / 2) / need) * need; if (ky < need) ky = need;
    nx = (int)(kx * SXl); ny = (int)(ky * YSl);
    printf("EW: SMs=%ld (queried) SX=%ld YSEG=%ld -> kx=%ld ky=%ld tiles=%ld (%%%ld = %ld) -> "
           "domain %dx%d\n",
           NSM, SXl, YSl, kx, ky, kx * ky, NSM, (kx * ky) % NSM, nx, ny);
  }

  if (Targ != TT) {
    printf("CONFIG ERROR: this binary is compiled for T=%d, CLI asked T=%d\n", TT, Targ);
    return 3;
  }
  const int ER = RAD * TT;
  if (nx <= 2 * ER || ny <= 2 * ER) {
    printf("CONFIG ERROR: tiny domain - valid region [%d, n-1-%d] is EMPTY for n <= %d "
           "(nx,ny = %d,%d)\n", ER, ER, 2 * ER, nx, ny);
    return 3;
  }
  if (ny < CFG::RTW + 2 * RAD) {
    printf("CONFIG ERROR: ny=%d shorter than the stream window span RTW+2*RAD=%d\n",
           ny, CFG::RTW + 2 * RAD);
    return 3;
  }
  if (CFG::SX <= 0) {
    printf("CONFIG ERROR: x-tile erosion exhausts the CTA row span (SX=%d)\n", CFG::SX);
    return 3;
  }

  std::vector<double> c(NC, 0.0);
  if (!strcmp(cset, "unit")) {
    c[0] = -(double)(4 * RAD);
    for (int i = 1; i < NC; ++i) c[i] = 1.0;
  } else if (!strcmp(cset, "asym")) {
    c[0] = -1.53;
    for (int d = 1; d <= RAD; ++d) {
      const int b = 4 * (d - 1) + 1; const double sc = 1.0 / d;
      const double base[4] = { 0.30, 0.35, 0.22, 0.27 };
      for (int i = 0; i < 4; ++i) c[b + i] = base[i] * sc + 0.013 * (d - 1) * (i + 1);
    }
  } else if (!strcmp(cset, "config")) {
    const double g[5] = { 0.38, 0.09, 0.13, 0.11, 0.15 };
    for (int i = 0; i < NC && i < 5; ++i) c[i] = g[i];
    for (int i = 5; i < NC; ++i) c[i] = 0.02 * (i - 4);
  } else if (!strcmp(cset, "rand")) {
    std::mt19937 rg(cseed); std::uniform_real_distribution<double> U(-1.0, 1.0);
    for (int i = 0; i < NC; ++i) c[i] = U(rg);
  } else if (!strcmp(cset, "poisson")) {
    c[0] = -(double)(4 * RAD);
    for (int d = 1; d <= RAD; ++d) {
      const int b = 4 * (d - 1) + 1;
      for (int i = 0; i < 4; ++i) c[b + i] = 1.0 / (double)d;
    }
  } else { printf("unknown cset '%s'\n", cset); return 2; }
  CS cf; for (int i = 0; i < NC; ++i) cf.v[i] = (REAL)c[i];

  const int pitch = ((nx + 3) / 4) * 4;
  const long N = (long)pitch * (long)ny;
  printf("=== tbs2d %s : %dx%d (pitch %d) mode=%s T=%d pad=%d cset=%s (cseed=%u iseed=%u) "
         "gate=%g [%s] oracle=%s\n",
         sizeof(REAL) == 4 ? "f32" : "f64", nx, ny, pitch, mode, TT, pad, cset, cseed, iseed,
         GATE, GATE_NOTE, ORACLE_NAME);
  printf("    coeffs =");
  for (int i = 0; i < NC; ++i) printf(" %.6g", c[i]);
  printf("\n");

  const bool impulse = (strncmp(base_mode, "impulse", 7) == 0);
  std::vector<double> h_in(N, 0.0);
  long imp_idx = -1; int ix = 0, iy = 0;
  if (impulse) {
    if      (!strcmp(base_mode, "impulse_corner00")) { ix = 0;              iy = 0; }
    else if (!strcmp(base_mode, "impulse_corner")) { ix = ER + 1;           iy = ER + 1; }
    else if (!strcmp(base_mode, "impulse_edge"))   { ix = nx / 2;           iy = ER + 1; }
    else if (!strcmp(base_mode, "impulse_warp"))   { ix = CFG::WARP_X;      iy = ny / 2; }
    else if (strcmp(base_mode, "impulse") != 0) {
      printf("CONFIG ERROR: unknown impulse sub-mode '%s' (expected impulse | impulse_corner00 | "
             "impulse_corner | impulse_edge | impulse_warp)\n", base_mode);
      return 3;
    }
    else                                           { ix = nx / 2;           iy = ny / 2; }
    if (ix_arg >= 0) ix = ix_arg;
    if (iy_arg >= 0) iy = iy_arg;
    if (ix < 0 || ix >= nx || iy < 0 || iy >= ny) {
      printf("CONFIG ERROR: impulse position (%d,%d) outside the domain\n", ix, iy); return 3; }
    imp_idx = (long)iy * pitch + ix;
    h_in[imp_idx] = 1.0;
    printf("    impulse at (x,y) = (%d,%d)   [WARP_X=%d SX=%d - warp seams at x = k*WARP_X "
           "inside each tile]\n", ix, iy, CFG::WARP_X, CFG::SX);
  } else {
    std::mt19937 rng(iseed); std::uniform_real_distribution<double> U(0.0, 1.0);
    for (int y = 0; y < ny; ++y)
      for (int x = 0; x < nx; ++x) h_in[(long)y * pitch + x] = U(rng);
  }
  std::vector<REAL> h_inr(N);
  for (long i = 0; i < N; ++i) h_inr[i] = (REAL)h_in[i];

  REAL *d_in = nullptr, *d_out = nullptr;
  CK(cudaMalloc(&d_in, N * sizeof(REAL)));
  CK(cudaMalloc(&d_out, N * sizeof(REAL)));
  CK(cudaMemcpy(d_in, h_inr.data(), N * sizeof(REAL), cudaMemcpyHostToDevice));
  const REAL SENT = (REAL)-12345.5, SENT_B = (REAL)54321.25;
  auto fill = [&](REAL v) { std::vector<REAL> s(N, v);
                            CK(cudaMemcpy(d_out, s.data(), N * sizeof(REAL), cudaMemcpyHostToDevice)); };

  const long vx = std::max(0, nx - 2 * ER), vy = std::max(0, ny - 2 * ER);

  if (!strcmp(base_mode, "bench") || !strcmp(base_mode, "anchor")) {
    const bool ANCH = !strcmp(base_mode, "anchor");
    for (int i = 0; i < 3; ++i) { fill(SENT); launch(d_in, d_out, pitch, nx, ny, pad, 0, cf); }
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    int inner = 1, nmeas = reps;
    if (ANCH) {
      CK(cudaEventRecord(a));
      launch(d_in, d_out, pitch, nx, ny, pad, 0, cf);
      CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
      float ms1; CK(cudaEventElapsedTime(&ms1, a, b));
      inner = std::max(1, (int)std::ceil(100.0 / std::max(1e-3, (double)ms1)));
      nmeas = std::max(5, reps);
      printf("anchor: single-launch %.4f ms -> inner=%d launches/span (>=100 ms), spans=%d\n",
             ms1, inner, nmeas);
    }
    std::vector<double> ts;
    for (int r = 0; r < nmeas; ++r) {
      CK(cudaEventRecord(a));
      for (int k = 0; k < inner; ++k) launch(d_in, d_out, pitch, nx, ny, pad, 0, cf);
      CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
      float ms; CK(cudaEventElapsedTime(&ms, a, b)); ts.push_back((double)ms / 1e3 / inner);
    }
    CK(cudaGetLastError());
    std::sort(ts.begin(), ts.end());
    double med = ts[nmeas / 2], mn = ts.front(), mx = ts.back();
    double full  = (double)nx * ny * (double)TT / med / 1e9;
    double valid = (double)vx * vy * (double)TT / med / 1e9;
    printf("%s spans=%d inner=%d T=%d t_med=%.4f ms spread=[%.4f,%.4f] ms (%.2f%%)\n",
           base_mode, nmeas, inner, TT, med * 1e3, mn * 1e3, mx * 1e3, (mx - mn) / med * 100);
    printf("  full-domain  GCells*step/s: %.1f\n", full);
    printf("  valid-region GCells*step/s (%ldx%ld): %.1f\n", vx, vy, valid);
    return 0;
  }

  std::vector<double> ref_cpu, ref_gpu;
  if (oracle_mode != ORACLE_GPU) {
    std::vector<double> cur(h_in);
    for (int t = 0; t < TT; ++t) {
      std::vector<double> nxt(N, 0.0); applyA(cur, nxt, nx, ny, pitch, c.data()); cur.swap(nxt);
    }
    ref_cpu.swap(cur);
  }
  if (oracle_mode != ORACLE_CPU) applyA_gpu(h_in, ref_gpu, nx, ny, pitch, c.data(), TT);
  const std::vector<double>& ref = (oracle_mode == ORACLE_CPU) ? ref_cpu : ref_gpu;

  double oracle_rel = 0.0; bool oracle_ok = true;
  if (oracle_mode == ORACLE_BOTH) {
    double omax = 0.0, odiff = 0.0;
    for (int y = ER; y <= ny - 1 - ER; ++y)
      for (int x = ER; x <= nx - 1 - ER; ++x) {
        const long i = (long)y * pitch + x;
        omax  = std::max(omax,  std::fabs(ref_cpu[i]));
        odiff = std::max(odiff, std::fabs(ref_gpu[i] - ref_cpu[i]));
      }
    oracle_rel = odiff / (omax > 0 ? omax : 1.0);
    oracle_ok = (oracle_rel <= ORACLE_GATE);
    printf("ORACLE-VALIDATION: gpu(fp64 naive) vs cpu(fp64 scalar) on the valid region: "
           "refmax=%.6e max_abs_diff=%.6e ORACLE_REL=%.3e gate=%g -> %s\n",
           omax, odiff, oracle_rel, ORACLE_GATE, oracle_ok ? "PASS" : "FAIL");
  }

  fill(SENT);  launch(d_in, d_out, pitch, nx, ny, pad, 0, cf);
  CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
  std::vector<REAL> hA(N); CK(cudaMemcpy(hA.data(), d_out, N * sizeof(REAL), cudaMemcpyDeviceToHost));
  fill(SENT_B); launch(d_in, d_out, pitch, nx, ny, pad, 0, cf);
  CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
  std::vector<REAL> hB(N); CK(cudaMemcpy(hB.data(), d_out, N * sizeof(REAL), cudaMemcpyDeviceToHost));

  double refmax = 0;
  for (int y = ER; y <= ny - 1 - ER; ++y) for (int x = ER; x <= nx - 1 - ER; ++x)
    refmax = std::max(refmax, std::fabs(ref[(long)y * pitch + x]));
  long written = 0, bad = 0, outside = 0, holes = 0, mism = 0, cone_bad = 0, cone_in = 0, padw = 0;
  long tcone_bad = 0, tcone_in = 0, tfront = 0, tfront_nz = 0;
  auto ceildiv = [](long a, long b) { return (a + b - 1) / b; };
  double maxrel = 0;
  long nonfinite_cmp = 0;
  int wx0 = nx, wx1 = -1, wy0 = ny, wy1 = -1;
  auto in_valid = [&](int x, int y) {
    return x >= ER && x <= nx - 1 - ER && y >= ER && y <= ny - 1 - ER; };
  for (int y = 0; y < ny; ++y) {
    for (int x = 0; x < pitch; ++x) {
      const long i = (long)y * pitch + x;
      const bool wA = (hA[i] != SENT), wB = (hB[i] != SENT_B), w = wA || wB;
      if (x >= nx) { if (w) ++padw; continue; }
      if (wA && wB && hA[i] != hB[i]) ++mism;
      if (w && !wA) hA[i] = hB[i];
      if (!w) { if (in_valid(x, y)) ++holes; continue; }
      ++written;
      wx0 = std::min(wx0, x); wx1 = std::max(wx1, x);
      wy0 = std::min(wy0, y); wy1 = std::max(wy1, y);
      if (!in_valid(x, y)) ++outside;
      const double rel = std::fabs((double)hA[i] - ref[i]) / (refmax > 0 ? refmax : 1.0);
      if (!std::isfinite(rel)) { ++nonfinite_cmp; ++bad; }
      else { maxrel = std::max(maxrel, rel); if (rel > GATE) ++bad; }
      if (impulse) {
        const long ax = std::abs(x - ix), ay = std::abs(y - iy);
        const long man = ax + ay;
        if (man > (long)ER) { if (hA[i] != (REAL)0) ++cone_bad; } else ++cone_in;
        const long mv = ceildiv(ax, RAD) + ceildiv(ay, RAD);
        if (mv > (long)TT) { if (hA[i] != (REAL)0) ++tcone_bad; } else {
          ++tcone_in;
          if (mv == (long)TT) { ++tfront; if (hA[i] != (REAL)0) ++tfront_nz; }
        }
      }
    }
  }
  printf("coverage: written=%ld bbox x[%d,%d] y[%d,%d]  expected [%d, n-1-%d]  pad_written=%ld\n",
         written, wx0, wx1, wy0, wy1, ER, ER, padw);
  printf("  written_outside_valid=%ld holes_inside_valid=%ld run_mismatch=%ld\n",
         outside, holes, mism);
  printf("correctness: refmax=%.6e max_rel_err=%.3e (rel to refmax)  bad(>%g)=%ld  margin=%.1fx\n",
         refmax, maxrel, GATE, bad, maxrel > 0 ? GATE / maxrel : 0.0);
  if (nonfinite_cmp)
    printf("  *** NON-FINITE COMPARISON: %ld valid-region cells compare non-finite (a NaN or Inf "
           "output word, or a NaN oracle value) -- counted into bad; the max_rel_err above is "
           "over the finite cells only\n", nonfinite_cmp);
  if (maxrel > GATE / 3.0)
    printf("  *** GATE-MARGIN FLAG: within 3x of the %g gate - review required "
           "(never loosen ad hoc)\n", GATE);
  bool ok = (bad == 0 && written > 0 && holes == 0 && outside == 0 && mism == 0 && padw == 0
             && oracle_ok);
  if (impulse) {
    printf("impulse cone: in-cone written=%ld  outside-cone NONZERO=%ld (must be 0; zeros exact)"
           "  [2D Manhattan radius RAD*T=%d]\n", cone_in, cone_bad, ER);
    printf("impulse cone TIGHT (ceil(|dx|/RAD)+ceil(|dy|/RAD) <= T=%d): in=%ld  outside NONZERO=%ld"
           "  frontier cells=%ld nonzero=%ld (must be equal)\n",
           TT, tcone_in, tcone_bad, tfront, tfront_nz);
    const bool corner00 = (ix == 0 && iy == 0);
    if (corner00) {
      long nz_val = 0, nz_ref = 0;
      for (int y = ER; y <= ny - 1 - ER; ++y)
        for (int x = ER; x <= nx - 1 - ER; ++x) {
          const long i = (long)y * pitch + x;
          if (hA[i] != (REAL)0 || hB[i] != (REAL)0) ++nz_val;
          if (ref[i] != 0.0) ++nz_ref;
        }
      printf("impulse (0,0) LITERAL corner: the support ball R*T=%d around (0,0) is Manhattan "
             "distance 2*R*T=%d from the valid region, so the WHOLE valid region must be exactly "
             "0 -> gpu nonzero=%ld (must be 0)  oracle nonzero=%ld (must be 0)\n",
             ER, 2 * ER, nz_val, nz_ref);
      printf("  (frontier-reach assertion exempted for this placement only; "
             "replaced by the exact-zero valid-region assertion above)\n");
      ok = ok && (nz_val == 0) && (nz_ref == 0) && (cone_bad == 0) && (tcone_bad == 0);
      printf("VERDICT: %s\n", ok ? "PASS" : "FAIL");
      return ok ? 0 : 1;
    }
    bool allpos = true; for (int i = 1; i < NC; ++i) if (!(c[i] > 0.0)) allpos = false;
    ok = ok && (cone_bad == 0) && (cone_in > 0) && (tcone_bad == 0) && (tfront > 0);
    if (allpos) ok = ok && (tfront_nz == tfront);
    else printf("  (mixed-sign coefficients: frontier-reach assertion relaxed, cancellation legal)\n");
  }
  printf("VERDICT: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
