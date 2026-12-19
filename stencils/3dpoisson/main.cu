// Harness for the 3D Poisson stencil (19-point, radius 1) kernel.
// Modes: correctness check against an FP64 CPU reference, impulse test, timing.
// One binary per configuration.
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
#ifdef RECEM_MERGE_Z
#error "RECEM_MERGE_Z was renamed RECEM_PIPELINE_UNROLL with inverted polarity: new value = 1 - old value."
#endif

#include "kernel.cuh"
#include <cstring>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <chrono>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#ifndef RECEM_F64
#define RECEM_F64 0
#endif
#if RECEM_F64
using REAL = double;
static constexpr double GATE = 1e-12;
static const char* GATE_NOTE = "fp64 gate";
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
#define RECEM_RTX 2
#endif
#ifdef RECEM_TILE_Y
#error "RECEM_TILE_Y was renamed RECEM_RTY (same values)."
#endif
#ifndef RECEM_RTY
#define RECEM_RTY 4
#endif
#ifndef RECEM_RTZ
#define RECEM_RTZ 4
#endif
#ifndef RECEM_BUF
#define RECEM_BUF 0
#endif
#ifndef RECEM_SCHED
#define RECEM_SCHED 0
#endif
#ifndef RECEM_TMA_DEPTH
#define RECEM_TMA_DEPTH 4
#endif
#ifndef RECEM_ZSEG
#define RECEM_ZSEG 123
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

static constexpr int RAD = RECEM_RAD, TT = RECEM_T;
static constexpr int NC = recem::POIS_N;
static constexpr int CENTER = recem::pois_center();
static_assert(NC == 19, "poisson tap count");
static_assert(CENTER >= 0 && recem::pois_off(CENTER, 0) == 0 && recem::pois_off(CENTER, 1) == 0 &&
                  recem::pois_off(CENTER, 2) == 0,
              "CENTER must be the all-zero offset row of the canonical order");
using CS = recem::CoeffSet<REAL, RAD>;
using CFG = recem::Cfg<REAL, RAD, TT, RECEM_RTX, RECEM_RTY, RECEM_RTZ, RECEM_BUF, RECEM_SCHED, RECEM_TMA_DEPTH, RECEM_ZSEG,
                     RECEM_TM_SHAPE_NUM, RECEM_MINCTA>;
static void launch(const REAL* in, REAL* out, int pitch, int plane, int nx, int ny, int nz,
                   int pad, cudaStream_t s, const CS& cf) {
  recem::recem_launch<REAL, RAD, TT, RECEM_RTX, RECEM_RTY, RECEM_RTZ, RECEM_BUF, RECEM_SCHED, RECEM_TMA_DEPTH, RECEM_ZSEG,
                  RECEM_TM_SHAPE_NUM, RECEM_MINCTA>(in, out, pitch, plane, nx, ny, nz, pad, s, cf);
}

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA err %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(2);} } while(0)

static void applyA(const std::vector<double>& in, std::vector<double>& out,
                   int nx, int ny, int nz, const double* c) {
  const long plane = (long)nx * ny;
  int off[NC][3];
  for (int i = 0; i < NC; ++i)
    for (int a = 0; a < 3; ++a) off[i][a] = recem::pois_off(i, a);
  #pragma omp parallel for collapse(2) schedule(static)
  for (int z = RAD; z < nz - RAD; ++z)
    for (int y = RAD; y < ny - RAD; ++y)
      for (int x = RAD; x < nx - RAD; ++x) {
        double acc = 0.0;
        for (int i = 0; i < NC; ++i)
          acc += c[i] * in[(long)(z + off[i][0]) * plane + (long)(y + off[i][1]) * nx
                          + (x + off[i][2])];
        out[(long)z * plane + (long)y * nx + x] = acc;
      }
}

static void oracle_apply_T(std::vector<double>& cur, int nx, int ny, int nz, const double* c,
                           int nsteps) {
  const size_t NN = (size_t)nx * (size_t)ny * (size_t)nz;
  for (int t = 0; t < nsteps; ++t) {
    std::vector<double> nxt(NN, 0.0);
    applyA(cur, nxt, nx, ny, nz, c);
    cur.swap(nxt);
  }
}

struct DevBufs {
  REAL* d_in = nullptr;
  REAL* d_out = nullptr;
  size_t n = 0;
  ~DevBufs() {
    if (d_in)  { cudaMemset(d_in,  0xCD, n * sizeof(REAL)); cudaFree(d_in); }
    if (d_out) { cudaMemset(d_out, 0xCD, n * sizeof(REAL)); cudaFree(d_out); }
  }
};
struct EvGuard {
  cudaEvent_t* a = nullptr;
  cudaEvent_t* b = nullptr;
  ~EvGuard() { if (a) cudaEventDestroy(*a); if (b) cudaEventDestroy(*b); }
};

static int run_case(int argc, char** argv) {
  int nx = argc > 1 ? atoi(argv[1]) : 512;
  int ny = argc > 2 ? atoi(argv[2]) : 512;
  int nz = argc > 3 ? atoi(argv[3]) : 512;
  const char* mode = argc > 4 ? argv[4] : "check";
  int reps = argc > 5 ? atoi(argv[5]) : 5;
  int Targ = argc > 6 ? atoi(argv[6]) : TT;
  int pad  = argc > 7 ? atoi(argv[7]) : 0;
  const char* cset = argc > 8 ? argv[8] : "config";
  unsigned cseed = argc > 9 ? (unsigned)strtoul(argv[9], nullptr, 10) : 20260729u;
  unsigned iseed = argc > 10 ? (unsigned)strtoul(argv[10], nullptr, 10) : 12345u;
  const char* place = argc > 11 ? argv[11] : "center";

#ifndef EW_GATE_W
#define EW_GATE_W 5
#endif
  const bool ew_mode = (!strcmp(mode, "ewcheck") || !strcmp(mode, "ewbench") || !strcmp(mode, "ewanchor"));
  if (ew_mode) {
    const int SXc = CFG::SX, SYc = CFG::SY;
    int kx = (448 + SXc - 1) / SXc;
    nx = kx * SXc;
    while (((long)nx * (long)sizeof(REAL)) % 16 != 0) { ++kx; nx = kx * SXc; }
    const int W = (!strcmp(mode, "ewbench") || !strcmp(mode, "ewanchor")) ? 37 : EW_GATE_W;
    ny = W * SYc;
    nz = 4 * 123;
    printf("EW domain (box stride): SX=%d SY=%d kx=%d W=%d -> %dx%dx%d\n",
           SXc, SYc, kx, W, nx, ny, nz);
    mode = (!strcmp(mode, "ewbench")) ? "bench" : (!strcmp(mode, "ewanchor") ? "anchor" : "check");
  }

  recem::recem_report<REAL, RAD, TT, RECEM_RTX, RECEM_RTY, RECEM_RTZ, RECEM_BUF, RECEM_SCHED, RECEM_TMA_DEPTH, RECEM_ZSEG,
                  RECEM_TM_SHAPE_NUM, RECEM_MINCTA>(pad);

  if (Targ != TT) {
    printf("CONFIG ERROR: this binary is compiled for T=%d, CLI asked T=%d\n", TT, Targ);
    return 3;
  }
  if (!recem::recem_pitch_ok(nx, sizeof(REAL))) {
    printf("CONFIG ERROR: domain refused - the TMA row pitch must be 16 B aligned, so nx must be "
           "a multiple of %zu at %s (nx=%d leaves nx * %zu B %% 16 == %ld).  Re-run with nx "
           "rounded to a multiple of %zu.\n",
           16 / sizeof(REAL), sizeof(REAL) == 4 ? "fp32" : "fp64", nx, sizeof(REAL),
           ((long)nx * (long)sizeof(REAL)) % 16, 16 / sizeof(REAL));
    return 3;
  }
  const int ER = RAD * TT;
  if (nx <= 2 * ER || ny <= 2 * ER || nz <= 2 * ER) {
    printf("CONFIG ERROR: tiny domain - valid region [%d, n-1-%d] is EMPTY for n <= %d "
           "(nx,ny,nz = %d,%d,%d)\n", ER, ER, 2 * ER, nx, ny, nz);
    return 3;
  }
  if (nz < RECEM_RTZ + 2 * RAD) {
    printf("CONFIG ERROR: nz=%d shorter than the window span RTZ+2*RAD=%d\n", nz, RECEM_RTZ + 2 * RAD);
    return 3;
  }
  if (CFG::SX <= 0 || CFG::SY <= 0) {
    printf("CONFIG ERROR: tile erosion exhausts the tile (SX=%d SY=%d)\n", CFG::SX, CFG::SY);
    return 3;
  }

  std::vector<double> c(NC, 0.0);
  if (!strcmp(cset, "unit")) {
    for (int i = 0; i < NC; ++i) c[i] = 1.0;
    c[CENTER] = -(double)(NC - 1);
  } else if (!strcmp(cset, "config") || !strcmp(cset, "asym")) {
    for (int i = 0; i < NC; ++i) c[i] = (double)recem::pois_config_coeff_numer(i) / 1024.0;
  } else if (!strcmp(cset, "classic")) {
    for (int i = 0; i < NC; ++i) c[i] = recem::pois_classic_coeff(i);
  } else if (!strcmp(cset, "rand")) {
    std::mt19937 rg(cseed); std::uniform_real_distribution<double> U(-1.0, 1.0);
    for (int i = 0; i < NC; ++i) c[i] = U(rg);
  } else if (!strcmp(cset, "poisson")) {
    std::mt19937 rg(cseed); std::uniform_real_distribution<double> U(0.05, 0.35);
    double s = 0.0;
    for (int i = 0; i < NC; ++i) { if (i != CENTER) { c[i] = U(rg); s += c[i]; } }
    c[CENTER] = -s - 0.17;
  } else { printf("unknown cset '%s'\n", cset); return 2; }
  CS cf; for (int i = 0; i < NC; ++i) cf.v[i] = (REAL)c[i];

  const int pitch = nx; const long plane = (long)nx * ny; const long N = plane * (long)nz;
  printf("=== tbs-poisson %s : %dx%dx%d mode=%s T=%d pad=%d cset=%s (cseed=%u iseed=%u) gate=%g "
         "[%s] PATH=TMA-CQ\n",
         sizeof(REAL) == 4 ? "f32" : "f64", nx, ny, nz, mode, TT, pad, cset, cseed, iseed, GATE,
         GATE_NOTE);
  printf("    coeffs[%d] =", NC);
  for (int i = 0; i < NC; ++i) printf(" %.6g", c[i]);
  printf("\n");

  std::vector<double> h_in((size_t)N, 0.0);
  const bool impulse = !strcmp(mode, "impulse");
  int ix = 0, iy = 0, iz = 0;
  if (impulse) {
    if (!strcmp(place, "center"))       { ix = nx / 2; iy = ny / 2; iz = nz / 2; }
    else if (!strcmp(place, "quarter")) { ix = nx / 4; iy = ny / 4; iz = nz / 4; }
    else { printf("unknown place '%s'\n", place); return 2; }
    h_in[(size_t)iz * plane + (size_t)iy * nx + ix] = 1.0;
    printf("    impulse place=%s at (%d,%d,%d)\n", place, ix, iy, iz);
  } else {
    std::mt19937 rng(iseed); std::uniform_real_distribution<double> U(0.0, 1.0);
    for (long i = 0; i < N; ++i) h_in[(size_t)i] = U(rng);
  }
  std::vector<REAL> h_inr((size_t)N);
  for (long i = 0; i < N; ++i) h_inr[(size_t)i] = (REAL)h_in[(size_t)i];

  DevBufs dev; dev.n = (size_t)N;
  CK(cudaMalloc(&dev.d_in, (size_t)N * sizeof(REAL)));
  CK(cudaMalloc(&dev.d_out, (size_t)N * sizeof(REAL)));
  REAL* const d_in = dev.d_in; REAL* const d_out = dev.d_out;
  CK(cudaMemcpy(d_in, h_inr.data(), (size_t)N * sizeof(REAL), cudaMemcpyHostToDevice));
  const REAL SENT = (REAL)-12345.5, SENT_B = (REAL)54321.25;
  auto fill = [&](REAL v) { std::vector<REAL> s((size_t)N, v);
                            CK(cudaMemcpy(d_out, s.data(), (size_t)N * sizeof(REAL), cudaMemcpyHostToDevice)); };

  if (!strcmp(mode, "anchor")) {
    for (int i = 0; i < 3; ++i) {
      for (int r = 0; r < reps; ++r) launch(d_in, d_out, pitch, (int)plane, nx, ny, nz, pad, 0, cf);
      CK(cudaDeviceSynchronize());
    }
    CK(cudaGetLastError());
    std::vector<double> spans; cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    EvGuard evg{&a, &b};
    for (int m = 0; m < 5; ++m) {
      CK(cudaEventRecord(a));
      for (int r = 0; r < reps; ++r) launch(d_in, d_out, pitch, (int)plane, nx, ny, nz, pad, 0, cf);
      CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
      float ms; CK(cudaEventElapsedTime(&ms, a, b)); spans.push_back((double)ms);
    }
    CK(cudaGetLastError());
    std::sort(spans.begin(), spans.end());
    const double span_ms = spans[2], per = span_ms / (double)reps;
    const double full = (double)nx * ny * nz * (double)TT / (per / 1e3) / 1e9;
    const long vx = std::max(0, nx - 2 * ER), vy = std::max(0, ny - 2 * ER), vz = std::max(0, nz - 2 * ER);
    const double valid = (double)vx * vy * vz * (double)TT / (per / 1e3) / 1e9;
    printf("anchor reps=%d spans_ms=[%.2f,%.2f,%.2f,%.2f,%.2f] median_span=%.2f ms %s per_launch=%.4f ms\n",
           reps, spans[0], spans[1], spans[2], spans[3], spans[4], span_ms,
           span_ms >= 100.0 ? "(>=100ms OK)" : "*** SPAN < 100 ms - raise reps ***", per);
    printf("  full-domain  GCells*step/s: %.1f\n", full);
    printf("  valid-region GCells*step/s (%ldx%ldx%ld): %.1f\n", vx, vy, vz, valid);
    return (span_ms >= 100.0) ? 0 : 4;
  }
  if (!strcmp(mode, "bench")) {
    for (int i = 0; i < 3; ++i) { fill(SENT); launch(d_in, d_out, pitch, (int)plane, nx, ny, nz, pad, 0, cf); }
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    std::vector<double> ts; cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    EvGuard evg{&a, &b};
    for (int r = 0; r < reps; ++r) {
      CK(cudaEventRecord(a));
      launch(d_in, d_out, pitch, (int)plane, nx, ny, nz, pad, 0, cf);
      CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
      float ms; CK(cudaEventElapsedTime(&ms, a, b)); ts.push_back(ms / 1e3);
    }
    CK(cudaGetLastError());
    std::sort(ts.begin(), ts.end());
    double med = ts[reps / 2], mn = ts.front(), mx = ts.back();
    double full = (double)nx * ny * nz * (double)TT / med / 1e9;
    long vx = std::max(0, nx - 2 * ER), vy = std::max(0, ny - 2 * ER), vz = std::max(0, nz - 2 * ER);
    double valid = (double)vx * vy * vz * (double)TT / med / 1e9;
    printf("bench reps=%d T=%d t_med=%.4f ms spread=[%.4f,%.4f] ms (%.1f%%)\n",
           reps, TT, med * 1e3, mn * 1e3, mx * 1e3, (mx - mn) / med * 100);
    printf("  full-domain  GCells*step/s: %.1f\n", full);
    printf("  valid-region GCells*step/s (%ldx%ldx%ld): %.1f\n", vx, vy, vz, valid);
    return 0;
  }

  std::vector<double> cur(h_in);
  oracle_apply_T(cur, nx, ny, nz, c.data(), TT);
  const std::vector<double>& ref = cur;

  fill(SENT);  launch(d_in, d_out, pitch, (int)plane, nx, ny, nz, pad, 0, cf);
  CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
  std::vector<REAL> hA((size_t)N); CK(cudaMemcpy(hA.data(), d_out, (size_t)N * sizeof(REAL), cudaMemcpyDeviceToHost));
  fill(SENT_B); launch(d_in, d_out, pitch, (int)plane, nx, ny, nz, pad, 0, cf);
  CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
  std::vector<REAL> hB((size_t)N); CK(cudaMemcpy(hB.data(), d_out, (size_t)N * sizeof(REAL), cudaMemcpyDeviceToHost));

  double refmax = 0;
  for (long i = 0; i < N; ++i) refmax = std::max(refmax, std::fabs(ref[(size_t)i]));
  long written = 0, bad = 0, outside = 0, holes = 0, mism = 0;
  long cone_bad = 0, cone_in = 0, tcone_bad = 0, tcone_in = 0, tcone_in_nz = 0,
       tfront = 0, tfront_nz = 0;
  double maxrel = 0;
  long nonfinite_cmp = 0;
  int bx0 = nx, bx1 = -1, by0 = ny, by1 = -1, bz0 = nz, bz1 = -1;
  int wx = -1, wy = -1, wz = -1;
  auto in_valid = [&](int x, int y, int z) {
    return x >= ER && x <= nx - 1 - ER && y >= ER && y <= ny - 1 - ER &&
           z >= ER && z <= nz - 1 - ER; };
  for (int z = 0; z < nz; ++z) for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) {
    const size_t i = (size_t)z * plane + (size_t)y * nx + x;
    const bool wA = (hA[i] != SENT), wB = (hB[i] != SENT_B);
    if (wA != wB || (wA && wB && hA[i] != hB[i])) ++mism;
    if (!(wA && wB)) { if (in_valid(x, y, z)) ++holes; continue; }
    ++written;
    bx0 = std::min(bx0, x); bx1 = std::max(bx1, x); by0 = std::min(by0, y); by1 = std::max(by1, y);
    bz0 = std::min(bz0, z); bz1 = std::max(bz1, z);
    if (!in_valid(x, y, z)) ++outside;
    const double rel = std::fabs((double)hA[i] - ref[i]) / (refmax > 0 ? refmax : 1.0);
    if (!std::isfinite(rel)) { ++nonfinite_cmp; ++bad; }
    else {
      if (rel > maxrel) { maxrel = rel; wx = x; wy = y; wz = z; }
      if (rel > GATE) ++bad;
    }
    if (impulse) {
      const long ax = std::abs(x - ix), ay = std::abs(y - iy), az = std::abs(z - iz);
      const long linf = std::max(ax, std::max(ay, az)), l1 = ax + ay + az;
      if (linf > (long)ER) { if (hA[i] != (REAL)0) ++cone_bad; } else ++cone_in;
      const long steps = std::max(linf, (l1 + 1) / 2);
      if (steps > (long)TT) { if (hA[i] != (REAL)0) ++tcone_bad; } else {
        ++tcone_in;
        if (hA[i] != (REAL)0) ++tcone_in_nz;
        if (steps == (long)TT) { ++tfront; if (hA[i] != (REAL)0) ++tfront_nz; }
      }
    }
  }
  printf("coverage: written=%ld bbox x[%d,%d] y[%d,%d] z[%d,%d]  expected [%d, n-1-%d]\n",
         written, bx0, bx1, by0, by1, bz0, bz1, ER, ER);
  printf("  written_outside_valid=%ld holes_inside_valid=%ld run_mismatch=%ld"
         "  [sentinel: symmetric, BOTH runs must write every valid cell]\n",
         outside, holes, mism);
  printf("correctness: refmax=%.6e max_rel_err=%.3e at (%d,%d,%d)  bad(>%g)=%ld\n",
         refmax, maxrel, wx, wy, wz, GATE, bad);
  if (nonfinite_cmp)
    printf("  *** NON-FINITE COMPARISON: %ld valid-region cells compare non-finite (a NaN or Inf "
           "output word, or a NaN oracle value) -- counted into bad; the max_rel_err above is "
           "over the finite cells only\n", nonfinite_cmp);
  bool ok = (bad == 0 && written > 0 && holes == 0 && outside == 0 && mism == 0);
  if (impulse) {
    printf("impulse cone: in-cone written=%ld  outside-cone NONZERO=%ld (must be 0; zeros are "
           "exact)  [LOOSE Chebyshev radius RAD*T=%d]\n", cone_in, cone_bad, ER);
    printf("impulse cone TIGHT DUAL (max|d| <= T=%d AND sum|d| <= 2T=%d): in=%ld nonzero=%ld  "
           "outside NONZERO=%ld (must be 0)  frontier cells=%ld nonzero=%ld\n",
           TT, 2 * TT, tcone_in, tcone_in_nz, tcone_bad, tfront, tfront_nz);
    bool allpos = true; for (int i = 0; i < NC; ++i) if (!(c[i] > 0.0)) allpos = false;
    ok = ok && (cone_bad == 0) && (cone_in > 0) && (tcone_bad == 0) && (tfront > 0);
    printf("  reach-mode: %s\n", allpos ? "STRONG" : "RELAXED");
    if (allpos) {
      ok = ok && (tcone_in_nz == tcone_in);
      printf("  positive reach: all-positive=yes -> in-cone nonzero=%ld/%ld (must be all), "
             "frontier %ld/%ld\n", tcone_in_nz, tcone_in, tfront_nz, tfront);
    } else {
      printf("  (mixed-sign coefficients: in-cone reach assertion relaxed, cancellation legal)\n");
    }
    if (!strcmp(cset, "config") || !strcmp(cset, "asym")) {
      if (!allpos)
        printf("  *** FAIL: the `config` cset must be ALL POSITIVE - the positive-reach "
               "assertion is derived from it and has silently disarmed\n");
      ok = ok && allpos;
    }
    if (!strcmp(cset, "classic")) {
      if (allpos)
        printf("  *** FAIL: the `classic` cset must NOT be all-positive - it is the only live "
               "exercise of the RELAXED reach branch and has silently disarmed it\n");
      ok = ok && !allpos;
    }
  }
  printf("VERDICT: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

static int run_batch(int argc, char** argv) {
  const char* path = (argc > 2 && strcmp(argv[2], "-") != 0) ? argv[2] : nullptr;
  FILE* f = stdin;
  if (path) {
    f = fopen(path, "r");
    if (!f) { printf("BATCH ERROR: cannot open case file '%s'\n", path); fflush(stdout); return 2; }
  }
  printf("##TBS-BATCH-START pid=%d src=%s\n", (int)getpid(), path ? path : "<stdin>");
  fflush(stdout);

  char line[4096];
  int idx = 0, nfail = 0;
  while (fgets(line, sizeof line, f)) {
    char* h = strchr(line, '#'); if (h) *h = '\0';
    char* av[13]; int ac = 0; av[ac++] = argv[0];
    bool toomany = false;
    for (char* t = strtok(line, " \t\r\n"); t; t = strtok(nullptr, " \t\r\n")) {
      if (ac >= 12) { toomany = true; break; }
      av[ac++] = t;
    }
    if (ac == 1) continue;
    ++idx;
    printf("##TBS-BATCH-BEGIN %d", idx);
    for (int i = 1; i < ac; ++i) printf(" %s", av[i]);
    printf("\n");
    fflush(stdout);
    int rc;
    if (ac < 5 || toomany) {
      printf("BATCH ERROR: case %d has %s field(s); the tuple is "
             "nx ny nz mode [reps T pad cset cseed iseed place] (4 to 11)\n",
             idx, toomany ? "more than 11" : "too few");
      rc = 2;
    } else {
      rc = run_case(ac, av);
    }
    fflush(stdout);
    printf("##TBS-BATCH-END %d rc=%d\n", idx, rc);
    fflush(stdout);
    if (rc != 0) ++nfail;
  }
  if (path) fclose(f);
  printf("##TBS-BATCH-DONE n=%d fail=%d\n", idx, nfail);
  fflush(stdout);
  return nfail == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  if (argc > 1 && !strcmp(argv[1], "batch")) return run_batch(argc, argv);
  return run_case(argc, argv);
}
