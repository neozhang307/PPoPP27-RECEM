// Checks that the offsets and coefficients in the kernel agree with config.h.
#include <cstdio>
#include <cmath>

#include "kernel.cuh"
#include "3dpoisson/config.h"

int main() {
  using cfg = recem::cfg_3dpoisson;
  int bad = 0;
  const int NCMP = (recem::POIS_N < cfg::N) ? recem::POIS_N : cfg::N;
  int off_ok = 0, coef_ok = 0, cls_ok = 0, corner_ok = 0, corners = 0;
  std::printf("== config tie: stencils/3dpoisson/config.h  <->  tbs (recem::pois_*) ==\n");
  if (recem::POIS_N != cfg::N)
    std::printf("  *** tap-count disagreement: comparing only the first %d rows\n", NCMP);

  if (cfg::N != recem::POIS_N) {
    std::printf("  *** N mismatch: cfg=%d tbs=%d\n", cfg::N, recem::POIS_N); ++bad;
  }
  if (cfg::SHAPE != recem::Shape::Poisson) {
    std::printf("  *** cfg SHAPE is not Shape::Poisson\n"); ++bad;
  }

  for (int i = 0; i < NCMP; ++i) {
    int row_ok = 1;
    for (int a = 0; a < 3; ++a)
      if (cfg::offset(i, a) != recem::pois_off(i, a)) {
        std::printf("  *** offset[%d][%d]: cfg=%d tbs=%d\n", i, a, cfg::offset(i, a),
                    recem::pois_off(i, a));
        ++bad; row_ok = 0;
      }
    off_ok += row_ok;
  }

  for (int i = 0; i < NCMP; ++i) {
    const double want = cfg::coeff(i);
    const double got  = (double)recem::pois_config_coeff_numer(i) / 1024.0;
    if (want != got) {
      std::printf("  *** coeff[%d]: cfg=%.17g  tbs `config` cset=%.17g  (delta %.3g)\n",
                  i, want, got, got - want);
      ++bad;
    } else ++coef_ok;
  }

  for (int i = 0; i < NCMP; ++i) {
    const double want = cfg::coeff_classic(i);
    const double got  = recem::pois_classic_coeff(i);
    if (want != got) {
      std::printf("  *** classic[%d] (off %d,%d,%d): cfg=%.17g  tbs=%.17g  (delta %.3g)\n",
                  i, recem::pois_off(i, 0), recem::pois_off(i, 1), recem::pois_off(i, 2), want, got,
                  got - want);
      ++bad;
    } else ++cls_ok;
  }

  int live = 0, map_ok = 0;
  for (int dz = -1; dz <= 1; ++dz)
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx) {
        const int m = recem::pois_idx(dz, dy, dx);
        const bool corner = (dz != 0 && dy != 0 && dx != 0);
        if (corner) {
          ++corners;
          if (m != -1) { std::printf("  *** corner (%d,%d,%d) maps to %d, must be -1\n",
                                     dz, dy, dx, m); ++bad; }
          else ++corner_ok;
          continue;
        }
        ++live;
        if (m < 0 || m >= recem::POIS_N) {
          std::printf("  *** live tap (%d,%d,%d) maps to %d\n", dz, dy, dx, m); ++bad; continue;
        }
        if (cfg::offset(m, 0) != dz || cfg::offset(m, 1) != dy || cfg::offset(m, 2) != dx) {
          std::printf("  *** map (%d,%d,%d)->%d but cfg row %d = (%d,%d,%d)\n", dz, dy, dx, m, m,
                      cfg::offset(m, 0), cfg::offset(m, 1), cfg::offset(m, 2)); ++bad;
        } else ++map_ok;
      }
  if (live != recem::POIS_N) {
    std::printf("  *** live tap count %d != %d\n", live, recem::POIS_N); ++bad;
  }
  if (recem::pois_center() != 9) {
    std::printf("  *** centre index %d != 9\n", recem::pois_center()); ++bad;
  }

  std::printf("  offsets %d/%d, `config` coefficients %d/%d, `classic` coefficients %d/%d, "
              "cube map %d/%d live + %d/%d corners rejected, centre %d -> %s\n",
              off_ok, NCMP, coef_ok, NCMP, cls_ok, NCMP, map_ok, live, corner_ok, corners,
              recem::pois_center(), bad ? "*** CONFIG TIE FAILED ***" : "CONFIG TIE OK");
  return bad ? 1 : 0;
}
