// Comparison harness of the 3dstar tree:
// ../3dstar/main.cu with its main renamed, plus compare_engine.cuh.
#define main recem_cmp_tree_main
#include "../3dstar/main.cu"
#undef main

#define RECEM_CMP_TREE "3dstar"
#define RECEM_CMP_DIMS 3

static bool recem_cmp_fill_coeffs(std::vector<double>& c, const char* cset) {
  if (!strcmp(cset, "unit")) {
    c[0] = -(double)(6 * RAD);
    for (int i = 1; i < NC; ++i) c[i] = 1.0;
    return true;
  }
  if (!strcmp(cset, "asym")) {
    c[0] = -1.53;
    for (int d = 1; d <= RAD; ++d) {
      const int b = 6 * (d - 1) + 1; const double sc = 1.0 / d;
      const double base[6] = { 0.30, 0.35, 0.22, 0.27, 0.18, 0.21 };
      for (int i = 0; i < 6; ++i) c[b + i] = base[i] * sc + 0.013 * (d - 1) * (i + 1);
    }
    return true;
  }
  return false;
}

#include "compare_engine.cuh"

int main(int argc, char** argv) { return recem_cmp_main(argc, argv); }
