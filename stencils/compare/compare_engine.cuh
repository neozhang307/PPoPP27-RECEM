// Timing loop shared by the comparison harnesses.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <ctime>
#include <string>
#include <vector>
#include <random>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <dlfcn.h>
#include <unistd.h>

#ifndef RECEM_CMP_TREE
#error "compare_engine.cuh: the including file must define RECEM_CMP_TREE"
#endif
#if !defined(RECEM_CMP_DIMS) || (RECEM_CMP_DIMS != 2 && RECEM_CMP_DIMS != 3)
#error "compare_engine.cuh: the including file must define RECEM_CMP_DIMS as 2 or 3"
#endif

#ifdef RECEM_NWARP
static constexpr int RECEM_CMP_NWARP_COL = RECEM_NWARP;
#else
static constexpr int RECEM_CMP_NWARP_COL = 0;
#endif

static constexpr std::uint64_t RECEM_CMP_WARM_MIN_BATCHES = 5;
static constexpr double        RECEM_CMP_WARM_MIN_SECONDS = 1.0;
static constexpr std::uint64_t RECEM_CMP_WARM_MAX_BATCHES = 1000000;
static constexpr int           RECEM_CMP_SAMPLES           = 15;
static constexpr double        RECEM_CMP_MIN_SAMPLE_SECONDS = 0.1;
static constexpr std::uint64_t RECEM_CMP_MAX_R             = (std::uint64_t{1} << 32);

static std::uint64_t recem_cmp_next_r(std::uint64_t cur, double elapsed, double target,
                                      std::uint64_t maxr) {
  if (!(elapsed > 0.0)) return cur > maxr / 2 ? maxr : cur * 2;
  const double factor = std::max(1.05, 1.05 * target / elapsed);
  const long double proposed = std::ceil(static_cast<long double>(cur) * factor);
  if (proposed >= static_cast<long double>(maxr)) return maxr;
  const auto nxt = static_cast<std::uint64_t>(proposed);
  return std::max(cur + 1, nxt);
}

struct RecemCmpStats {
  double median = 0, minimum = 0, maximum = 0, q1 = 0, q3 = 0, iqr = 0, mean = 0, cv = 0;
};
static double recem_cmp_quantile(const std::vector<double>& sorted, double p) {
  const double pos = p * (double)(sorted.size() - 1);
  const size_t lo = (size_t)std::floor(pos), hi = (size_t)std::ceil(pos);
  const double fr = pos - (double)lo;
  return sorted[lo] + fr * (sorted[hi] - sorted[lo]);
}
static RecemCmpStats recem_cmp_stats(const std::vector<double>& v) {
  RecemCmpStats s;
  std::vector<double> sorted(v);
  std::sort(sorted.begin(), sorted.end());
  s.minimum = sorted.front(); s.maximum = sorted.back();
  s.q1 = recem_cmp_quantile(sorted, 0.25);
  s.median = recem_cmp_quantile(sorted, 0.50);
  s.q3 = recem_cmp_quantile(sorted, 0.75);
  s.iqr = s.q3 - s.q1;
  double acc = 0; for (double x : v) acc += x;
  s.mean = acc / (double)v.size();
  double sq = 0; for (double x : v) { const double d = x - s.mean; sq += d * d; }
  const double sd = std::sqrt(sq / (double)v.size());
  s.cv = s.mean == 0.0 ? 0.0 : sd / std::fabs(s.mean);
  return s;
}

struct RecemCmpNvml {
  void* h = nullptr;
  int (*init_fn)() = nullptr;
  int (*shutdown_fn)() = nullptr;
  int (*by_bus_fn)(const char*, void**) = nullptr;
  int (*clock_fn)(void*, int, unsigned int*) = nullptr;
  void* dev = nullptr;
  bool ready = false;
};
static void recem_cmp_nvml_open(RecemCmpNvml& n, const char* busid) {
  n.h = dlopen("libnvidia-ml.so.1", RTLD_NOW);
  if (!n.h) return;
  n.init_fn     = (int (*)())dlsym(n.h, "nvmlInit_v2");
  n.shutdown_fn = (int (*)())dlsym(n.h, "nvmlShutdown");
  n.by_bus_fn   = (int (*)(const char*, void**))dlsym(n.h, "nvmlDeviceGetHandleByPciBusId_v2");
  n.clock_fn    = (int (*)(void*, int, unsigned int*))dlsym(n.h, "nvmlDeviceGetClockInfo");
  if (!n.init_fn || !n.shutdown_fn || !n.by_bus_fn || !n.clock_fn) return;
  if (n.init_fn() != 0) return;
  if (n.by_bus_fn(busid, &n.dev) != 0) { n.shutdown_fn(); return; }
  n.ready = true;
}
static long recem_cmp_sm_clock_mhz(RecemCmpNvml& n) {
  if (!n.ready) return -1;
  unsigned int mhz = 0;
  if (n.clock_fn(n.dev,  1, &mhz) != 0) return -1;
  return (long)mhz;
}
static void recem_cmp_nvml_close(RecemCmpNvml& n) {
  if (n.ready) n.shutdown_fn();
  if (n.h) dlclose(n.h);
}

struct RecemCmpGeom {
  long credited[3] = {0, 0, 0};
  long alloc[3]    = {0, 0, 0};
  long valid[3]    = {0, 0, 0};
  long pitch = 0;
  long plane = 0;
  long n_elems = 0;
  int  er = 0;
};

static bool recem_cmp_make_geom(const long credited[3], RecemCmpGeom& g, std::string& err) {
  g.er = RAD * TT;
  for (int a = 0; a < RECEM_CMP_DIMS; ++a) {
    if (credited[a] < 1) { err = "credited extent must be positive"; return false; }
    g.credited[a] = credited[a];
    g.alloc[a] = credited[a] + 2 * (long)g.er;
  }
#if RECEM_CMP_DIMS == 3
  {
    long nx = g.alloc[0];
    int  bumps = 0;
    while (!recem::recem_pitch_ok((int)nx, sizeof(REAL))) {
      ++nx; ++bumps;
      if (bumps > 8) { err = "could not align the x allocation to the TMA row-pitch law"; return false; }
    }
    g.alloc[0] = nx;
  }
  g.pitch = g.alloc[0];
  g.plane = g.alloc[0] * g.alloc[1];
  g.n_elems = g.plane * g.alloc[2];
#else
  g.pitch = ((g.alloc[0] + 3) / 4) * 4;
  g.plane = 0;
  g.n_elems = g.pitch * g.alloc[1];
#endif
  for (int a = 0; a < RECEM_CMP_DIMS; ++a) {
    g.valid[a] = g.alloc[a] - 2 * (long)g.er;
    if (g.valid[a] < g.credited[a]) { err = "internal: valid region smaller than credited"; return false; }
  }
  if ((double)g.n_elems * sizeof(REAL) > 64.0 * 1024 * 1024 * 1024) {
    err = "allocation exceeds the 64 GiB sanity ceiling"; return false;
  }
  return true;
}

struct RecemCmpSample {
  std::uint64_t r = 0;
  double event_s = 0;
  double wall_s = 0;
  double gsps = 0;
};

static std::string recem_cmp_join_dims(const long v[3]) {
  char buf[96];
#if RECEM_CMP_DIMS == 3
  snprintf(buf, sizeof buf, "%ldx%ldx%ld", v[0], v[1], v[2]);
#else
  snprintf(buf, sizeof buf, "%ldx%ld", v[0], v[1]);
#endif
  return std::string(buf);
}

static const char* RECEM_CMP_TSV_HEADER =
    "tree\tcfgtag\tdtype\trad\tT\tnwarp\tbuf\tsched\tdomain_credited\talloc\tpitch\ter\t"
    "valid_extents\tcredited_extents\tupdates_per_invocation\tgate\tcset\twarmup_batches\t"
    "warmup_s\tcalib_batches\tsamples_n\tR_per_sample\tsample_ms_list\trate_gsps_list\t"
    "median_gsps\tmin_gsps\tq1_gsps\tq3_gsps\tiqr_gsps\tmean_gsps\tcv\tmax_gsps\tdie_bus_id\t"
    "sm_count\tclk_sm_mhz_before\tclk_sm_mhz_after\tclk_sm_mhz_max\tgrade\thost\tstamp";
static constexpr int RECEM_CMP_TSV_COLUMNS = 40;

static void recem_cmp_usage(const char* argv0) {
  printf("usage: %s [credited_x credited_y%s] [--tsv=PATH] [--die-label=STR] [--cset=NAME]\n"
         "          [--skip-gate]\n"
         "  credited extents default to %s (the common comparison domain).\n"
         "  --tsv=PATH      append the one-row TSV record to PATH (header written if new/empty)\n"
         "  --die-label=STR free-form die label recorded next to the PCI bus id (optional)\n"
         "  --cset=NAME     coefficient set for gate AND measurement (default asym)\n"
         "  --skip-gate     machinery-validation runs only: NOT QUOTABLE, refuses --tsv\n",
         argv0, RECEM_CMP_DIMS == 3 ? " credited_z" : "",
         RECEM_CMP_DIMS == 3 ? "512^3" : "16384^2");
}

static int recem_cmp_main(int argc, char** argv) {
  long credited[3] = {0, 0, 0};
  const long def2[3] = {16384, 16384, 0}, def3[3] = {512, 512, 512};
  const long* defc = (RECEM_CMP_DIMS == 3) ? def3 : def2;
  for (int a = 0; a < 3; ++a) credited[a] = defc[a];
  std::string tsv_path, die_label, cset = "asym";
  bool skip_gate = false;
  {
    std::vector<const char*> pos;
    for (int i = 1; i < argc; ++i) {
      if (!strncmp(argv[i], "--tsv=", 6)) tsv_path = argv[i] + 6;
      else if (!strncmp(argv[i], "--die-label=", 12)) die_label = argv[i] + 12;
      else if (!strncmp(argv[i], "--cset=", 7)) cset = argv[i] + 7;
      else if (!strcmp(argv[i], "--skip-gate")) skip_gate = true;
      else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { recem_cmp_usage(argv[0]); return 0; }
      else if (!strncmp(argv[i], "--", 2)) {
        printf("CONFIG ERROR: unknown flag '%s'\n", argv[i]); recem_cmp_usage(argv[0]); return 2;
      } else pos.push_back(argv[i]);
    }
    if (!pos.empty()) {
      if ((int)pos.size() != RECEM_CMP_DIMS) {
        printf("CONFIG ERROR: expected %d credited extents, got %zu\n", RECEM_CMP_DIMS, pos.size());
        return 2;
      }
      for (int a = 0; a < RECEM_CMP_DIMS; ++a) credited[a] = atol(pos[a]);
    }
  }
  if (skip_gate && !tsv_path.empty()) {
    printf("CONFIG ERROR: --skip-gate refuses --tsv - an ungated rate is never recorded\n");
    return 2;
  }
  if (TT < 2) {
    printf("CONFIG ERROR: compiled T=%d; T=1 is outside the supported temporal-depth envelope\n", TT);
    return 3;
  }

  RecemCmpGeom g; std::string err;
  if (!recem_cmp_make_geom(credited, g, err)) {
    printf("CONFIG ERROR: %s\n", err.c_str());
    return 3;
  }

  char cfgtag[128];
#ifdef RECEM_CMP_TAG
  snprintf(cfgtag, sizeof cfgtag, "%s", RECEM_CMP_TAG);
#else
  snprintf(cfgtag, sizeof cfgtag, "rad%d_t%d_n%d_buf%d_sched%d", RAD, TT,
           RECEM_CMP_NWARP_COL, RECEM_BUF, RECEM_SCHED);
#endif
  const char* dtype = sizeof(REAL) == 4 ? "fp32" : "fp64";

  int dev = 0; CK(cudaGetDevice(&dev));
  char busid[64] = {0};
  CK(cudaDeviceGetPCIBusId(busid, sizeof busid, dev));
  int sm_count = 0;
  CK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
  RecemCmpNvml nvml; recem_cmp_nvml_open(nvml, busid);
  const long clk_before = recem_cmp_sm_clock_mhz(nvml);

  printf("=== compare-contract harness : tree=%s cfg=%s %s D=T=%d ER=%d\n",
         RECEM_CMP_TREE, cfgtag, dtype, TT, g.er);
  printf("    credited=%s alloc=%s pitch=%ld valid=%s cset=%s\n",
         recem_cmp_join_dims(g.credited).c_str(), recem_cmp_join_dims(g.alloc).c_str(),
         g.pitch, recem_cmp_join_dims(g.valid).c_str(), cset.c_str());
  printf("    die=%s%s%s sm_count=%d clk_sm_before=%ld MHz\n", busid,
         die_label.empty() ? "" : " label=", die_label.c_str(), sm_count, clk_before);

  std::uint64_t updates_inv = (std::uint64_t)TT;
  for (int a = 0; a < RECEM_CMP_DIMS; ++a) updates_inv *= (std::uint64_t)g.credited[a];
  printf("    updates/invocation = credited volume x D = %llu\n",
         (unsigned long long)updates_inv);

  std::vector<double> c(NC, 0.0);
  if (!recem_cmp_fill_coeffs(c, cset.c_str())) {
    printf("CONFIG ERROR: unknown cset '%s' for the comparison path\n", cset.c_str());
    recem_cmp_nvml_close(nvml);
    return 2;
  }
  CS cf; for (int i = 0; i < NC; ++i) cf.v[i] = (REAL)c[i];

  const unsigned cseed = 20260819u, iseed = 12345u;
  char gate_line[256] = {0};
  if (skip_gate) {
    printf("*** GATE SKIPPED (--skip-gate): machinery validation only - every rate below is\n"
           "*** NOT QUOTABLE and no TSV row will be written.\n");
    snprintf(gate_line, sizeof gate_line, "SKIPPED");
  } else {
    char sx[24], sy[24], sz[24], st[24], scs[24], sis[24];
    snprintf(sx, sizeof sx, "%ld", g.alloc[0]);
    snprintf(sy, sizeof sy, "%ld", g.alloc[1]);
    snprintf(sz, sizeof sz, "%ld", g.alloc[2]);
    snprintf(st, sizeof st, "%d", TT);
    snprintf(scs, sizeof scs, "%u", cseed);
    snprintf(sis, sizeof sis, "%u", iseed);
    char reps[] = "3", pad0[] = "0", mode_check[] = "check";
    std::vector<char*> ga;
    ga.push_back(argv[0]);
    ga.push_back(sx); ga.push_back(sy);
#if RECEM_CMP_DIMS == 3
    ga.push_back(sz);
#endif
    ga.push_back(mode_check); ga.push_back(reps); ga.push_back(st); ga.push_back(pad0);
    ga.push_back(const_cast<char*>(cset.c_str())); ga.push_back(scs); ga.push_back(sis);
    printf("--- gate: running the tree's own `check` at the measurement allocation ---\n");
    fflush(stdout);
    const int grc = recem_cmp_tree_main((int)ga.size(), ga.data());
    printf("--- gate rc=%d ---\n", grc);
    if (grc != 0) {
      printf("GATE FAIL: no measurement is taken and no TSV row is written (rc=%d)\n", grc);
      recem_cmp_nvml_close(nvml);
      return 5;
    }
    snprintf(gate_line, sizeof gate_line, "PASS");
  }

  std::vector<REAL> h_in((size_t)g.n_elems, (REAL)0);
  {
    std::mt19937 rng(iseed);
    std::uniform_real_distribution<double> U(0.0, 1.0);
#if RECEM_CMP_DIMS == 3
    for (long i = 0; i < g.n_elems; ++i) h_in[(size_t)i] = (REAL)U(rng);
#else
    for (long y = 0; y < g.alloc[1]; ++y)
      for (long x = 0; x < g.alloc[0]; ++x) h_in[(size_t)(y * g.pitch + x)] = (REAL)U(rng);
#endif
  }
  REAL *d_in = nullptr, *d_out = nullptr;
  CK(cudaMalloc(&d_in,  (size_t)g.n_elems * sizeof(REAL)));
  CK(cudaMalloc(&d_out, (size_t)g.n_elems * sizeof(REAL)));
  CK(cudaMemcpy(d_in, h_in.data(), (size_t)g.n_elems * sizeof(REAL), cudaMemcpyHostToDevice));
  CK(cudaMemset(d_out, 0, (size_t)g.n_elems * sizeof(REAL)));

  cudaStream_t stream = nullptr;
  CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaEvent_t ev_a = nullptr, ev_b = nullptr;
  CK(cudaEventCreate(&ev_a)); CK(cudaEventCreate(&ev_b));

  auto prepare_sync = [&]() {
    CK(cudaMemsetAsync(d_out, 0, (size_t)g.n_elems * sizeof(REAL), stream));
    CK(cudaStreamSynchronize(stream));
  };
  auto enqueue = [&]() {
#if RECEM_CMP_DIMS == 3
    launch(d_in, d_out, (int)g.pitch, (int)g.plane, (int)g.alloc[0], (int)g.alloc[1],
           (int)g.alloc[2], 0, stream, cf);
#else
    launch(d_in, d_out, (int)g.pitch, (int)g.alloc[0], (int)g.alloc[1], 0, stream, cf);
#endif
    CK(cudaPeekAtLastError());
  };
  auto time_span = [&](std::uint64_t r) -> double {
    CK(cudaEventRecord(ev_a, stream));
    for (std::uint64_t k = 0; k < r; ++k) enqueue();
    CK(cudaEventRecord(ev_b, stream));
    CK(cudaEventSynchronize(ev_b));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, ev_a, ev_b));
    return (double)ms * 1e-3;
  };

  prepare_sync();
  enqueue();
  CK(cudaStreamSynchronize(stream));
  prepare_sync();

  std::uint64_t warm_batches = 0;
  double warm_seconds = 0.0;
  std::vector<double> warm_spans;
  while ((warm_batches < RECEM_CMP_WARM_MIN_BATCHES ||
          warm_seconds < RECEM_CMP_WARM_MIN_SECONDS) &&
         warm_batches < RECEM_CMP_WARM_MAX_BATCHES) {
    const double s = time_span(1);
    warm_seconds += s;
    warm_spans.push_back(s);
    ++warm_batches;
  }
  if (warm_batches < RECEM_CMP_WARM_MIN_BATCHES || warm_seconds < RECEM_CMP_WARM_MIN_SECONDS) {
    printf("MEASUREMENT ERROR: warm-up policy cannot be met\n");
    recem_cmp_nvml_close(nvml);
    return 4;
  }
  {
    std::vector<double> ws(warm_spans);
    std::sort(ws.begin(), ws.end());
    printf("warmup: batches=%llu seconds=%.4f (policy: >=%llu batches AND >=%.1f s)  "
           "single-invocation span median=%.4f ms\n",
           (unsigned long long)warm_batches, warm_seconds,
           (unsigned long long)RECEM_CMP_WARM_MIN_BATCHES, RECEM_CMP_WARM_MIN_SECONDS,
           ws[ws.size() / 2] * 1e3);
  }

  std::uint64_t r = 1, calib_batches = 0;
  std::vector<RecemCmpSample> samples;
  auto one_attempt = [&](std::uint64_t rr, RecemCmpSample& out) {
    const auto w0 = std::chrono::steady_clock::now();
    prepare_sync();
    const double es = time_span(rr);
    const auto w1 = std::chrono::steady_clock::now();
    out.r = rr;
    out.event_s = es;
    out.wall_s = std::chrono::duration<double>(w1 - w0).count();
    out.gsps = (double)updates_inv * (double)rr / es * 1e-9;
  };
  while (true) {
    RecemCmpSample s{};
    one_attempt(r, s);
    ++calib_batches;
    if (s.event_s >= RECEM_CMP_MIN_SAMPLE_SECONDS) break;
    const std::uint64_t nr =
        recem_cmp_next_r(r, s.event_s, RECEM_CMP_MIN_SAMPLE_SECONDS, RECEM_CMP_MAX_R);
    if (nr == r) {
      printf("MEASUREMENT ERROR: minimum sample duration cannot be met\n");
      recem_cmp_nvml_close(nvml);
      return 4;
    }
    r = nr;
  }
  printf("calibration: batches=%llu -> R=%llu\n", (unsigned long long)calib_batches,
         (unsigned long long)r);
  while ((int)samples.size() < RECEM_CMP_SAMPLES) {
    RecemCmpSample s{};
    one_attempt(r, s);
    if (s.event_s < RECEM_CMP_MIN_SAMPLE_SECONDS) {
      const std::uint64_t nr =
          recem_cmp_next_r(r, s.event_s, RECEM_CMP_MIN_SAMPLE_SECONDS, RECEM_CMP_MAX_R);
      if (nr == r) {
        printf("MEASUREMENT ERROR: cannot retain a policy-compliant sample\n");
        recem_cmp_nvml_close(nvml);
        return 4;
      }
      r = nr;
      ++calib_batches;
      continue;
    }
    samples.push_back(s);
    printf("sample %2zu: R=%llu event=%.4f s wall=%.4f s (reset+sync outside events: "
           "wall-event=%.4f s) rate=%.3f GStencil/s\n",
           samples.size(), (unsigned long long)s.r, s.event_s, s.wall_s,
           s.wall_s - s.event_s, s.gsps);
  }

  const long clk_after = recem_cmp_sm_clock_mhz(nvml);
  recem_cmp_nvml_close(nvml);

  std::vector<double> rates;
  for (const auto& s : samples) rates.push_back(s.gsps);
  const RecemCmpStats st = recem_cmp_stats(rates);

  printf("RESULT %s %s %s credited=%s D=%d median=%.3f GStencil/s  "
         "min=%.3f q1=%.3f q3=%.3f iqr=%.3f mean=%.3f cv=%.5f max=%.3f%s\n",
         RECEM_CMP_TREE, cfgtag, dtype, recem_cmp_join_dims(g.credited).c_str(), TT,
         st.median, st.minimum, st.q1, st.q3, st.iqr, st.mean, st.cv, st.maximum,
         skip_gate ? "  *** NOT QUOTABLE (gate skipped) ***" : "");
  printf("clk_sm_mhz before=%ld after=%ld max=%ld\n", clk_before, clk_after,
         std::max(clk_before, clk_after));

  if (!tsv_path.empty()) {
    std::string r_list, ms_list, rate_list;
    char tmp[64];
    for (size_t i = 0; i < samples.size(); ++i) {
      snprintf(tmp, sizeof tmp, "%s%llu", i ? "," : "", (unsigned long long)samples[i].r);
      r_list += tmp;
      snprintf(tmp, sizeof tmp, "%s%.6f", i ? "," : "", samples[i].event_s * 1e3);
      ms_list += tmp;
      snprintf(tmp, sizeof tmp, "%s%.6f", i ? "," : "", samples[i].gsps);
      rate_list += tmp;
    }
    char host[128] = {0};
    if (gethostname(host, sizeof host - 1) != 0) snprintf(host, sizeof host, "unknown");
    char stamp[64];
    {
      const time_t now = time(nullptr);
      struct tm tmv;
      localtime_r(&now, &tmv);
      strftime(stamp, sizeof stamp, "%Y-%m-%dT%H:%M:%S", &tmv);
    }
    bool need_header = false;
    {
      FILE* fr = fopen(tsv_path.c_str(), "r");
      if (!fr) {
        need_header = true;
      } else {
        char first[2048];
        if (!fgets(first, sizeof first, fr)) {
          need_header = true;
        } else {
          size_t len = strlen(first);
          while (len > 0 && (first[len - 1] == '\n' || first[len - 1] == '\r')) first[--len] = '\0';
          if (strcmp(first, RECEM_CMP_TSV_HEADER) != 0) {
            fclose(fr);
            printf("TSV ERROR: '%s' carries a different header than this writer's %d-column "
                   "compare-contract schema - refusing to append (schemas are never silently "
                   "mixed).  Point --tsv at a new file.\n",
                   tsv_path.c_str(), RECEM_CMP_TSV_COLUMNS);
            return 6;
          }
        }
        fclose(fr);
      }
    }
    FILE* f = fopen(tsv_path.c_str(), "a");
    if (!f) {
      printf("TSV ERROR: cannot open '%s' for append\n", tsv_path.c_str());
      return 6;
    }
    if (need_header) fprintf(f, "%s\n", RECEM_CMP_TSV_HEADER);
    fprintf(f,
            "%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%s\t%s\t%ld\t%d\t%s\t%s\t%llu\t%s\t%s\t%llu\t%.4f\t"
            "%llu\t%d\t%s\t%s\t%s\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%s%s%s\t%d\t"
            "%ld\t%ld\t%ld\t%s\t%s\t%s\n",
            RECEM_CMP_TREE, cfgtag, dtype, RAD, TT, RECEM_CMP_NWARP_COL, RECEM_BUF, RECEM_SCHED,
            recem_cmp_join_dims(g.credited).c_str(), recem_cmp_join_dims(g.alloc).c_str(),
            g.pitch, g.er, recem_cmp_join_dims(g.valid).c_str(),
            recem_cmp_join_dims(g.credited).c_str(), (unsigned long long)updates_inv, gate_line,
            cset.c_str(), (unsigned long long)warm_batches, warm_seconds,
            (unsigned long long)calib_batches, (int)samples.size(), r_list.c_str(),
            ms_list.c_str(), rate_list.c_str(), st.median, st.minimum, st.q1, st.q3, st.iqr,
            st.mean, st.cv, st.maximum, busid, die_label.empty() ? "" : "|", die_label.c_str(),
            sm_count, clk_before, clk_after, std::max(clk_before, clk_after),
            "compare-contract", host, stamp);
    fclose(f);
    printf("TSV row appended to %s\n", tsv_path.c_str());
  }

  CK(cudaEventDestroy(ev_a)); CK(cudaEventDestroy(ev_b));
  CK(cudaStreamDestroy(stream));
  CK(cudaFree(d_in)); CK(cudaFree(d_out));
  return 0;
}
