// Harness for the 2D box stencil kernel.
// Modes: correctness check against an FP64 CPU reference, impulse test, timing.
// One binary per configuration.
#include "kernel.cuh"
#include <cstring>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <chrono>

#ifdef RECEM_RTZ
#error "RECEM_RTZ is not a knob of the 2D trees: the window depth is derived, RTW = 2*RAD + RTY. Set RECEM_RTY instead."
#endif
#ifdef RECEM_ZSEG
#error "RECEM_ZSEG is the 3D spelling; this tree streams along y. Use RECEM_YSEG."
#endif
#ifdef RECEM_MERGE_Z
#error "RECEM_MERGE_Z was renamed RECEM_PIPELINE_UNROLL with inverted polarity: new value = 1 - old value."
#endif
#ifdef RECEM_MERGE_Y
#error "RECEM_MERGE_Y was renamed RECEM_PIPELINE_UNROLL with inverted polarity: new value = 1 - old value."
#endif
#ifdef RECEM_RING_LAW
#error "RECEM_RING_LAW was removed: the halo ring size is derived. Drop the flag."
#endif
#ifdef RECEM_HALO_RING_LAW
#error "RECEM_HALO_RING_LAW is no longer an input: the halo ring size is derived. Drop the flag."
#endif
#ifdef RECEM_LEAD
#error "RECEM_LEAD was renamed RECEM_TMA_DEPTH (same values). The plan and ledger column is still named lead."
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
#ifndef RECEM_RAMP_STAR
#define RECEM_RAMP_STAR 0
#endif
#ifndef RECEM_CQ_POISON
#define RECEM_CQ_POISON 0
#endif
#ifndef RECEM_ORIGIN_STAR
#define RECEM_ORIGIN_STAR 0
#endif
#ifndef RECEM_ALLOW_TEST_CONTROL
#define RECEM_ALLOW_TEST_CONTROL 0
#endif
#if (RECEM_RING_POISON || RECEM_SEAM_POISON || RECEM_BUF_POISON || RECEM_PARK_ALIAS || RECEM_RAMP_STAR || RECEM_CQ_POISON || RECEM_ORIGIN_STAR) && !RECEM_ALLOW_TEST_CONTROL
#error "RECEM_RING_POISON, RECEM_SEAM_POISON, RECEM_BUF_POISON, RECEM_PARK_ALIAS, RECEM_RAMP_STAR, RECEM_CQ_POISON, RECEM_ORIGIN_STAR are TEST-ONLY negative controls: build them only with -DRECEM_ALLOW_TEST_CONTROL=1."
#endif

static constexpr int RAD = RECEM_RAD, TT = RECEM_T, W2 = 2 * RECEM_RAD + 1, NC = W2 * W2;
static constexpr int CTR = (NC - 1) / 2;
using CS = recem::CoeffSet<REAL, RAD>;
using KNOBS = recem::Knobs<RECEM_NWARP, RECEM_FENCE_MODE, RECEM_TEMPORAL_UNROLL, RECEM_PIPELINE_UNROLL,
                         RECEM_OPFORM, RECEM_RING_POISON, RECEM_SEAM_POISON,
                         RECEM_BUF_POISON, RECEM_PARK_ALIAS, RECEM_RAMP_STAR, RECEM_CQ_POISON,
                         RECEM_ORIGIN_STAR>;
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
      double a = 0.0;
      for (int dy = -RAD; dy <= RAD; ++dy)
        for (int dx = -RAD; dx <= RAD; ++dx)
          a += c[(dy + RAD) * W2 + (dx + RAD)] * in[row + (long)dy * pitch + x + dx];
      out[row + x] = a;
    }
  }
}

struct OracleCoeff { double v[NC]; };

__global__ void oracle_box_fp64_step(const double* __restrict__ in, double* __restrict__ out,
                                     int nx, int ny, int pitch, OracleCoeff c) {
  const int x = RAD + (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = RAD + (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= nx - RAD || y >= ny - RAD) return;
  const long row = (long)y * pitch;
  double a = 0.0;
  for (int dy = -RAD; dy <= RAD; ++dy)
    for (int dx = -RAD; dx <= RAD; ++dx)
      a = __dadd_rn(a, __dmul_rn(c.v[(dy + RAD) * W2 + (dx + RAD)],
                                 in[row + (long)dy * pitch + x + dx]));
  out[row + x] = a;
}

static void applyA_gpu_T(const std::vector<double>& h_in, std::vector<double>& out,
                         int nx, int ny, int pitch, const double* c, int T) {
  const long N = (long)pitch * (long)ny;
  double *da = nullptr, *db = nullptr;
  CK(cudaMalloc(&da, N * sizeof(double)));
  CK(cudaMalloc(&db, N * sizeof(double)));
  OracleCoeff oc; for (int i = 0; i < NC; ++i) oc.v[i] = c[i];
  CK(cudaMemcpy(da, h_in.data(), N * sizeof(double), cudaMemcpyHostToDevice));
  const dim3 blk(64, 4);
  const int ix = std::max(1, nx - 2 * RAD), iy = std::max(1, ny - 2 * RAD);
  const dim3 grd((unsigned)((ix + blk.x - 1) / blk.x), (unsigned)((iy + blk.y - 1) / blk.y));
  for (int t = 0; t < T; ++t) {
    CK(cudaMemset(db, 0, N * sizeof(double)));
    oracle_box_fp64_step<<<grd, blk>>>(da, db, nx, ny, pitch, oc);
    CK(cudaGetLastError());
    std::swap(da, db);
  }
  out.resize(N);
  CK(cudaMemcpy(out.data(), da, N * sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaFree(da)); CK(cudaFree(db));
}

static long lgcd(long a, long b) { while (b) { long t = a % b; a = b; b = t; } return a; }

static constexpr double ORACLE_GATE = 1e-12;

int main(int argc, char** argv) {
  const char* oracle_mode = "gpu";
  int sent_probe = 0;
  { int w = 1;
    for (int i = 1; i < argc; ++i) {
      if (!strncmp(argv[i], "--oracle=", 9)) { oracle_mode = argv[i] + 9; continue; }
      if (!strncmp(argv[i], "--sentinel-probe=", 17)) { sent_probe = atoi(argv[i] + 17); continue; }
      argv[w++] = argv[i];
    }
    argc = w; }
  if (sent_probe < 0 || sent_probe > 3) {
    printf("CONFIG ERROR: --sentinel-probe must be 0 (off) | 1 | 2 | 3\n");
    return 2;
  }
  if (strcmp(oracle_mode, "gpu") && strcmp(oracle_mode, "cpu") && strcmp(oracle_mode, "both")) {
    printf("CONFIG ERROR: unknown --oracle='%s' (expected gpu | cpu | both)\n", oracle_mode);
    return 2;
  }
  const bool want_cpu = (!strcmp(oracle_mode, "cpu")  || !strcmp(oracle_mode, "both"));
  const bool want_gpu = (!strcmp(oracle_mode, "gpu")  || !strcmp(oracle_mode, "both"));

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

  auto CI = [](int dy, int dx) { return (dy + RAD) * W2 + (dx + RAD); };
  std::vector<double> c(NC, 0.0);
  const char* cset_note = "";
  if (!strcmp(cset, "unit")) {
    for (int i = 0; i < NC; ++i) c[i] = 1.0;
    c[CTR] = -(double)(NC - 1);
    cset_note = "SYMMETRIC (diagnostic only)";
  } else if (!strcmp(cset, "asym")) {
    for (int dy = -RAD; dy <= RAD; ++dy)
      for (int dx = -RAD; dx <= RAD; ++dx)
        c[CI(dy, dx)] = 0.11 + 0.037 * (dx + RAD) + 0.071 * (dy + RAD)
                             + 0.013 * (dx + RAD) * (dy + RAD);
    c[CTR] = -1.53;
  } else if (!strcmp(cset, "config")) {
    for (int dy = -RAD; dy <= RAD; ++dy)
      for (int dx = -RAD; dx <= RAD; ++dx)
        c[CI(dy, dx)] = 0.04 + 0.017 * (dy + RAD) + 0.029 * (dx + RAD);
    c[CTR] = 0.38;
  } else if (!strcmp(cset, "rand") || !strcmp(cset, "randpc")) {
    const bool pc = !strcmp(cset, "randpc");
    std::mt19937 rg(cseed); std::uniform_real_distribution<double> U(-1.0, 1.0);
    int draws = 0;
    for (;;) {
      ++draws;
      for (int i = 0; i < NC; ++i) c[i] = U(rg);
      int np = 0, nn = 0;
      for (int i = 0; i < NC; ++i) { if (c[i] > 0.0) ++np; else if (c[i] < 0.0) ++nn; }
      if (np >= 1 && nn >= 1 && (!pc || c[CTR] > 0.0)) break;
      if (draws > 10000) { printf("CONFIG ERROR: rejection sampling failed to build a "
                                  "mixed-sign%s cset\n", pc ? " positive-centre" : ""); return 3; }
    }
    cset_note = pc ? "mixed-sign BY CONSTRUCTION, POSITIVE CENTRE (rejection-sampled)"
                   : "mixed-sign BY CONSTRUCTION (rejection-sampled)";
  } else if (!strcmp(cset, "poisson")) {
    for (int dy = -RAD; dy <= RAD; ++dy)
      for (int dx = -RAD; dx <= RAD; ++dx) {
        const int r = std::max(std::abs(dx), std::abs(dy));
        c[CI(dy, dx)] = 1.0 / (double)(r > 0 ? r : 1) + 0.03 * (dx + RAD) + 0.017 * (dy + RAD);
      }
    c[CTR] = -(double)(NC - 1);
    cset_note = "negative centre";
  } else if (!strcmp(cset, "filter118")) {
    printf("CONFIG ERROR: cset 'filter118' (EBISU 2d9pt {7,5,9;12,15,12;9,5,7}/118) is BANNED as a "
           "test coefficient set - it is W/E symmetric in its middle row and 180-degree point "
           "symmetric overall, so it MASKS W/E and N/S transposition bugs."
           "  It is legitimate only inside the EBISU baseline's own --check.  Use asym / rand / "
           "randpc / poisson / config.\n");
    return 3;
  } else { printf("unknown cset '%s'\n", cset); return 2; }
  CS cf; for (int i = 0; i < NC; ++i) cf.v[i] = (REAL)c[i];

  const int pitch = ((nx + 3) / 4) * 4;
  const long N = (long)pitch * (long)ny;
  printf("=== tbs2d %s : %dx%d (pitch %d) mode=%s T=%d pad=%d cset=%s (cseed=%u iseed=%u) "
         "gate=%g [%s] oracle=%s\n",
         sizeof(REAL) == 4 ? "f32" : "f64", nx, ny, pitch, mode, TT, pad, cset, cseed, iseed,
         GATE, GATE_NOTE, oracle_mode);
  printf("    coeffs[(dy,dx) row-major, %d values] =", NC);
  for (int i = 0; i < NC; ++i) printf(" %.6g", c[i]);
  printf("\n");
  {
    int np = 0, nn = 0;
    for (int i = 0; i < NC; ++i) { if (c[i] > 0.0) ++np; else if (c[i] < 0.0) ++nn; }
    bool sym_we = true, sym_ns = true, sym_pt = true;
    for (int dy = -RAD; dy <= RAD; ++dy)
      for (int dx = -RAD; dx <= RAD; ++dx) {
        if (c[CI(dy, dx)] != c[CI(dy, -dx)]) sym_we = false;
        if (c[CI(dy, dx)] != c[CI(-dy, dx)]) sym_ns = false;
        if (c[CI(dy, dx)] != c[CI(-dy, -dx)]) sym_pt = false;
      }
    printf("    cset-audit: '%s' %s| positive=%d negative=%d zero=%d centre=%+.6g (%s) | "
           "symmetry: W/E=%s N/S=%s point=%s\n",
           cset, *cset_note ? cset_note : "", np, nn, NC - np - nn, c[CTR],
           c[CTR] > 0 ? "POSITIVE centre" : (c[CTR] < 0 ? "negative centre" : "ZERO centre"),
           sym_we ? "SYMMETRIC" : "asym", sym_ns ? "SYMMETRIC" : "asym",
           sym_pt ? "SYMMETRIC" : "asym");
    if (sym_we || sym_ns || sym_pt)
      printf("    *** cset-audit NOTE: this set has a symmetry, so it CANNOT catch the "
             "corresponding transposition bug - legitimate only as a cone/diagnostic class "
             "***\n");
    if (!strcmp(cset, "rand") || !strcmp(cset, "randpc")) {
      if (!(np >= 1 && nn >= 1)) {
        printf("CONFIG ERROR: cset '%s' must be mixed-sign BY CONSTRUCTION (positive>=1 and "
               "negative>=1); got positive=%d negative=%d\n", cset, np, nn); return 3; }
      if (!strcmp(cset, "randpc") && !(c[CTR] > 0.0)) {
        printf("CONFIG ERROR: cset 'randpc' must have a POSITIVE centre by construction; "
               "got %+.6g\n", c[CTR]); return 3; }
    }
    if (!strcmp(cset, "asym") && (sym_we || sym_ns || sym_pt)) {
      printf("CONFIG ERROR: the 'asym' default gate cset became symmetric (W/E=%d N/S=%d pt=%d) - "
             "it would mask transposition bugs\n", (int)sym_we, (int)sym_ns, (int)sym_pt);
      return 3;
    }
  }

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
  using SU = std::conditional_t<sizeof(REAL) == 4, uint32_t, uint64_t>;
  const SU SENT_A_BITS = (sizeof(REAL) == 4) ? (SU)0x7FF5A5A5ull : (SU)0x7FF5A5A5A5A5A5A5ull;
  const SU SENT_B_BITS = (sizeof(REAL) == 4) ? (SU)0xFFFA5A5Aull : (SU)0xFFFA5A5A5A5A5A5Aull;
  auto bits_of = [](REAL v) { SU u; memcpy(&u, &v, sizeof(SU)); return u; };
  auto real_of = [](SU u) { REAL v; memcpy(&v, &u, sizeof(REAL)); return v; };
  const REAL SENT = real_of(SENT_A_BITS), SENT_B = real_of(SENT_B_BITS);
  const bool sent_ok = (SENT != SENT) && (SENT_B != SENT_B) && (SENT_A_BITS != SENT_B_BITS);
  auto fill = [&](REAL v) { std::vector<REAL> s(N, v);
                            CK(cudaMemcpy(d_out, s.data(), N * sizeof(REAL), cudaMemcpyHostToDevice)); };

  const long vx = std::max(0, nx - 2 * ER), vy = std::max(0, ny - 2 * ER);

  if (!strcmp(base_mode, "bench") || !strcmp(base_mode, "anchor")) {
    const bool ANCH = !strcmp(base_mode, "anchor");
    for (int i = 0; i < 3; ++i) { fill(SENT); launch(d_in, d_out, pitch, nx, ny, pad, 0, cf); }
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    int inner = 1, nmeas = reps;
    const double SPAN_LAW_MS = 100.0;
    const double SPAN_MARGIN = 1.15;
    int resizes = 0;
    std::vector<double> ts, span_ms;
    if (ANCH) {
      CK(cudaEventRecord(a));
      launch(d_in, d_out, pitch, nx, ny, pad, 0, cf);
      CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
      float ms1; CK(cudaEventElapsedTime(&ms1, a, b));
      inner = std::max(1, (int)std::ceil(SPAN_LAW_MS * SPAN_MARGIN / std::max(1e-3, (double)ms1)));
      nmeas = std::max(5, reps);
      printf("anchor: single-launch %.6f ms -> inner=%d launches/span (>=100 ms), spans=%d"
             " (sized at %.0f ms = %.0f x %.2f margin)\n",
             ms1, inner, nmeas, SPAN_LAW_MS * SPAN_MARGIN, SPAN_LAW_MS, SPAN_MARGIN);
    }
    for (;;) {
      ts.clear(); span_ms.clear();
      for (int r = 0; r < nmeas; ++r) {
        CK(cudaEventRecord(a));
        for (int k = 0; k < inner; ++k) launch(d_in, d_out, pitch, nx, ny, pad, 0, cf);
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        span_ms.push_back((double)ms);
        ts.push_back((double)ms / 1e3 / inner);
      }
      if (!ANCH) break;
      const double smin = *std::min_element(span_ms.begin(), span_ms.end());
      if (smin >= SPAN_LAW_MS || resizes >= 3) break;
      const int old_inner = inner;
      inner = std::max(inner + 1,
                       (int)std::ceil(inner * SPAN_LAW_MS * SPAN_MARGIN / std::max(1e-3, smin)));
      ++resizes;
      printf("anchor: RESIZE %d - measured min span %.3f ms < %.0f ms law; inner %d -> %d\n",
             resizes, smin, SPAN_LAW_MS, old_inner, inner);
    }
    CK(cudaGetLastError());
    if (ANCH) {
      std::vector<double> sp(span_ms); std::sort(sp.begin(), sp.end());
      const double smin = sp.front(), smed = sp[sp.size() / 2], smax = sp.back();
      const bool law_ok = (smin >= SPAN_LAW_MS);
      printf("anchor: spans_ms min=%.3f med=%.3f max=%.3f law>=%.0f resizes=%d LAW=%s\n",
             smin, smed, smax, SPAN_LAW_MS, resizes, law_ok ? "PASS" : "FAIL");
      if (!law_ok) {
        fprintf(stderr, "ANCHOR PROTOCOL VIOLATION: shortest timed span %.3f ms < %.0f ms after "
                        "%d re-size(s) - this run is NOT quotable\n", smin, SPAN_LAW_MS, resizes);
        return 4;
      }
    }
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
  double t_cpu_ms = 0.0, t_gpu_ms = 0.0;
  if (want_cpu) {
    const auto tc0 = std::chrono::steady_clock::now();
    std::vector<double> cur(h_in);
    for (int t = 0; t < TT; ++t) {
      std::vector<double> nxt(N, 0.0); applyA(cur, nxt, nx, ny, pitch, c.data()); cur.swap(nxt);
    }
    ref_cpu.swap(cur);
    t_cpu_ms = std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - tc0).count();
  }
  if (want_gpu) {
    const auto tg0 = std::chrono::steady_clock::now();
    applyA_gpu_T(h_in, ref_gpu, nx, ny, pitch, c.data(), TT);
    CK(cudaDeviceSynchronize());
    t_gpu_ms = std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - tg0).count();
  }
  bool oracle_val_ok = true;
  if (want_cpu && want_gpu) {
    double omax = 0.0, odiff = 0.0; long obits = 0, ocells = 0;
    for (int y = 0; y < ny; ++y)
      for (int x = 0; x < nx; ++x) {
        const long i = (long)y * pitch + x;
        omax  = std::max(omax,  std::fabs(ref_cpu[i]));
        odiff = std::max(odiff, std::fabs(ref_cpu[i] - ref_gpu[i]));
        uint64_t ba, bb; memcpy(&ba, &ref_cpu[i], 8); memcpy(&bb, &ref_gpu[i], 8);
        if (ba != bb) ++obits;
        ++ocells;
      }
    const double orel = odiff / (omax > 0.0 ? omax : 1.0);
    oracle_val_ok = (orel <= ORACLE_GATE);
    printf("ORACLE-VALIDATION: cells=%ld refmax=%.6e max_abs_diff=%.3e rel=%.3e (gate %g) "
           "bit_mismatch=%ld  %s\n", ocells, omax, odiff, orel, ORACLE_GATE, obits,
           oracle_val_ok ? "PASS" : "FAIL");
  }
  char spd[64]; spd[0] = '\0';
  if (want_cpu && want_gpu && t_gpu_ms > 0.0)
    snprintf(spd, sizeof spd, "  cpu/gpu=%.1fx", t_cpu_ms / t_gpu_ms);
  printf("oracle: mode=%s  cpu=%.1f ms  gpu=%.1f ms%s\n", oracle_mode, t_cpu_ms, t_gpu_ms, spd);
  const std::vector<double>& ref = want_cpu ? ref_cpu : ref_gpu;

  fill(SENT);  launch(d_in, d_out, pitch, nx, ny, pad, 0, cf);
  CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
  std::vector<REAL> hA(N); CK(cudaMemcpy(hA.data(), d_out, N * sizeof(REAL), cudaMemcpyDeviceToHost));
  fill(SENT_B); launch(d_in, d_out, pitch, nx, ny, pad, 0, cf);
  CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
  std::vector<REAL> hB(N); CK(cudaMemcpy(hB.data(), d_out, N * sizeof(REAL), cudaMemcpyDeviceToHost));

  long probe_cell = -1;
  if (sent_probe) {
    for (int y = ER; y <= ny - 1 - ER && probe_cell < 0; ++y)
      for (int x = ER; x <= nx - 1 - ER; ++x) {
        const long i = (long)y * pitch + x;
        if (bits_of(hA[i]) != SENT_A_BITS && bits_of(hB[i]) != SENT_B_BITS) { probe_cell = i; break; }
      }
    printf("*** SENTINEL PROBE %d - TEST-ONLY trap-16 instrument self-test, never a delivery row: "
           "%s at valid cell index %ld (x=%ld,y=%ld) ***\n", sent_probe,
           sent_probe == 1 ? "run B un-writes the cell" :
           sent_probe == 2 ? "run A un-writes the cell" : "the two runs disagree on the cell",
           probe_cell, probe_cell < 0 ? -1 : probe_cell % pitch, probe_cell < 0 ? -1 : probe_cell / pitch);
    if (probe_cell < 0) { printf("CONFIG ERROR: no both-written valid cell to probe\n"); return 3; }
    if (sent_probe == 1)      hB[probe_cell] = SENT_B;
    else if (sent_probe == 2) hA[probe_cell] = SENT;
    else                      hB[probe_cell] = (REAL)(hB[probe_cell] + (REAL)1);
  }

  double refmax = 0;
  for (int y = ER; y <= ny - 1 - ER; ++y) for (int x = ER; x <= nx - 1 - ER; ++x)
    refmax = std::max(refmax, std::fabs(ref[(long)y * pitch + x]));
  long written = 0, bad = 0, outside = 0, holes = 0, mism = 0, cone_bad = 0, cone_in = 0, padw = 0;
  long onesided = 0, nonfin = 0;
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
      const bool wA = (bits_of(hA[i]) != SENT_A_BITS), wB = (bits_of(hB[i]) != SENT_B_BITS);
      const bool both = wA && wB, any = wA || wB;
      if (x >= nx) { if (any) ++padw; continue; }
      if (wA != wB) ++onesided;
      if (both && hA[i] != hB[i]) ++mism;
      if (!in_valid(x, y)) { if (any) ++outside; }
      if (!both) { if (in_valid(x, y)) ++holes; continue; }
      ++written;
      wx0 = std::min(wx0, x); wx1 = std::max(wx1, x);
      wy0 = std::min(wy0, y); wy1 = std::max(wy1, y);
      if (!std::isfinite((double)hA[i])) ++nonfin;
      const double rel = std::fabs((double)hA[i] - ref[i]) / (refmax > 0 ? refmax : 1.0);
      if (!std::isfinite(rel)) { ++nonfinite_cmp; ++bad; }
      else { maxrel = std::max(maxrel, rel); if (rel > GATE) ++bad; }
      if (impulse) {
        const long ax = std::abs(x - ix), ay = std::abs(y - iy);
        const long che = std::max(ax, ay);
        if (che > (long)ER) { if (hA[i] != (REAL)0) ++cone_bad; } else ++cone_in;
        const long mv = std::max(ceildiv(ax, RAD), ceildiv(ay, RAD));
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
  printf("trap16: law=INTERSECTION(both runs write every valid cell; holes=!(wa&&wb)) "
         "sentinelA=0x%llx sentinelB=0x%llx (extreme bit patterns: exp all-ones + non-zero "
         "mantissa = NaN, unreachable by finite FMA arithmetic; detection is BITWISE) "
         "sentinels_ok=%d one_sided_writes=%ld nonfinite_written=%ld probe=%d\n",
         (unsigned long long)SENT_A_BITS, (unsigned long long)SENT_B_BITS,
         (int)sent_ok, onesided, nonfin, sent_probe);
  printf("correctness: refmax=%.6e max_rel_err=%.3e (rel to refmax)  bad(>%g)=%ld  margin=%.1fx\n",
         refmax, maxrel, GATE, bad, maxrel > 0 ? GATE / maxrel : 0.0);
  if (nonfinite_cmp)
    printf("  *** NON-FINITE COMPARISON: %ld valid-region cells compare non-finite (a NaN or Inf "
           "output word, or a NaN oracle value) -- counted into bad; the max_rel_err above is "
           "over the finite cells only\n", nonfinite_cmp);
  if (maxrel > GATE / 3.0)
    printf("  *** GATE-MARGIN FLAG: within 3x of the %g gate - review required "
           "(never loosen ad hoc)\n", GATE);
  {
    uint64_t dig = 1469598103934665603ull;
    long dign = 0;
    for (int y = ER; y <= ny - 1 - ER; ++y)
      for (int x = ER; x <= nx - 1 - ER; ++x) {
        const unsigned* wp = reinterpret_cast<const unsigned*>(&hA[(long)y * pitch + x]);
        for (int k = 0; k < (int)(sizeof(REAL) / 4); ++k)
          dig = (dig ^ (uint64_t)wp[k]) * 1099511628211ull;
        ++dign;
      }
    printf("bitdigest: cells=%ld fnv1a64=0x%016llx (raw %s bit patterns of the valid region, "
           "row-major; op-form identity instrument, NOT a gate)\n",
           dign, (unsigned long long)dig, sizeof(REAL) == 4 ? "fp32" : "fp64");
  }
  bool ok = (bad == 0 && written > 0 && holes == 0 && outside == 0 && mism == 0 && padw == 0
             && onesided == 0 && nonfin == 0 && sent_ok && oracle_val_ok);
  if (impulse) {
    printf("impulse cone: in-cone written=%ld  outside-cone NONZERO=%ld (must be 0; zeros exact)"
           "  [2D CHEBYSHEV radius RAD*T=%d]\n", cone_in, cone_bad, ER);
    printf("impulse cone TIGHT (max(ceil(|dx|/RAD),ceil(|dy|/RAD)) <= T=%d): in=%ld  outside "
           "NONZERO=%ld  frontier cells=%ld nonzero=%ld (must be equal)\n",
           TT, tcone_in, tcone_bad, tfront, tfront_nz);
    const bool corner00 = (ix == 0 && iy == 0);
    if (corner00) {
      long nz_val = 0, nz_ref = 0, nz_off = 0;
      const long icorner = (long)ER * pitch + ER;
      for (int y = ER; y <= ny - 1 - ER; ++y)
        for (int x = ER; x <= nx - 1 - ER; ++x) {
          const long i = (long)y * pitch + x;
          const bool nzg = (hA[i] != (REAL)0 || hB[i] != (REAL)0);
          if (nzg) { ++nz_val; if (i != icorner) ++nz_off; }
          if (ref[i] != 0.0) { ++nz_ref; }
        }
      const double ccorner = c[CI(-RAD, -RAD)];
      const bool corner_expected = (ccorner != 0.0);
      const bool corner_nz_gpu = (hA[icorner] != (REAL)0 && hB[icorner] != (REAL)0);
      const bool corner_nz_ref = (ref[icorner] != 0.0);
      printf("impulse (0,0) LITERAL corner [BOX]: the CHEBYSHEV ball R*T=%d TOUCHES the valid "
             "region in exactly one cell (%d,%d) = c[(-R,-R)]^T with c[(-R,-R)]=%+.6g -> "
             "gpu nonzero in valid=%ld (of which OFF the corner=%ld, must be 0)  oracle nonzero=%ld"
             "  corner nonzero: gpu=%d oracle=%d (both must be %d)\n",
             ER, ER, ER, ccorner, nz_val, nz_off, nz_ref,
             (int)corner_nz_gpu, (int)corner_nz_ref, (int)corner_expected);
      ok = ok && (nz_off == 0) && (cone_bad == 0) && (tcone_bad == 0)
              && (corner_nz_gpu == corner_expected) && (corner_nz_ref == corner_expected);
      printf("VERDICT: %s\n", ok ? "PASS" : "FAIL");
      return ok ? 0 : 1;
    }
    bool allpos = true; for (int i = 0; i < NC; ++i) if (i != CTR && !(c[i] > 0.0)) allpos = false;
    ok = ok && (cone_bad == 0) && (cone_in > 0) && (tcone_bad == 0) && (tfront > 0);
    if (allpos) ok = ok && (tfront_nz == tfront);
    else printf("  (mixed-sign coefficients: frontier-reach assertion relaxed, cancellation legal)\n");
  }
  printf("VERDICT: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
