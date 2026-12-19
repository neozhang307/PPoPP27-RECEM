// Comparison harness of the 3dbox tree:
// ../3dbox/main.cu with its main renamed, plus compare_engine.cuh.
#define main recem_cmp_tree_main
#include "../3dbox/main.cu"
#undef main

#define RECEM_CMP_TREE "3dbox"
#define RECEM_CMP_DIMS 3

static bool recem_cmp_fill_coeffs(std::vector<double>& c, const char* cset) {
  const int center = NC / 2;
  if (!strcmp(cset, "unit")) {
    for (int i = 0; i < NC; ++i) c[i] = 1.0;
    c[center] = -(double)(NC - 1);
    return true;
  }
  if (!strcmp(cset, "asym") || !strcmp(cset, "config")) {
    for (int i = 0; i < NC; ++i)
      c[i] = (i == center ? 66.0 : (double)(2 * i + 3)) / 1024.0;
    return true;
  }
  return false;
}

#include "compare_engine.cuh"

int main(int argc, char** argv) { return recem_cmp_main(argc, argv); }
