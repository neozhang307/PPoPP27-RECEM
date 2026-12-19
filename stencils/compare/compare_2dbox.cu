// Comparison harness of the 2dbox tree:
// ../2dbox/main.cu with its main renamed, plus compare_engine.cuh.
#define main recem_cmp_tree_main
#include "../2dbox/main.cu"
#undef main

#define RECEM_CMP_TREE "2dbox"
#define RECEM_CMP_DIMS 2

static bool recem_cmp_fill_coeffs(std::vector<double>& c, const char* cset) {
  if (!strcmp(cset, "unit")) {
    for (int i = 0; i < NC; ++i) c[i] = 1.0;
    c[CTR] = -(double)(NC - 1);
    return true;
  }
  if (!strcmp(cset, "asym")) {
    for (int dy = -RAD; dy <= RAD; ++dy)
      for (int dx = -RAD; dx <= RAD; ++dx)
        c[(dy + RAD) * W2 + (dx + RAD)] = 0.11 + 0.037 * (dx + RAD) + 0.071 * (dy + RAD)
                                               + 0.013 * (dx + RAD) * (dy + RAD);
    c[CTR] = -1.53;
    return true;
  }
  return false;
}

#include "compare_engine.cuh"

int main(int argc, char** argv) { return recem_cmp_main(argc, argv); }
