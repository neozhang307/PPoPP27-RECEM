// Shape of the 3D Poisson stencil: 19 points at radius 1, the 3x3x3 box without its 8 corners.
#pragma once

#include "types.h"

namespace recem {

struct cfg_3dpoisson {
  static constexpr const char* name = "3dpoisson";
  static constexpr int DIMS = 3;
  static constexpr int N = 19;
  static constexpr Shape SHAPE = Shape::Poisson;

  RECEM_HD static constexpr int offset(int i, int axis) {
    constexpr int OFF[N][3] = {
        {-1, -1,  0},
        {-1,  0, -1}, {-1,  0, 0}, {-1,  0, +1},
        {-1, +1,  0},
        { 0, -1, -1}, { 0, -1, 0}, { 0, -1, +1},
        { 0,  0, -1}, { 0,  0, 0}, { 0,  0, +1},
        { 0, +1, -1}, { 0, +1, 0}, { 0, +1, +1},
        {+1, -1,  0},
        {+1,  0, -1}, {+1,  0, 0}, {+1,  0, +1},
        {+1, +1,  0},
    };
    return OFF[i][axis];
  }

  RECEM_HD static constexpr double coeff(int i) {
    constexpr double COEF[N] = {
         3.0/1024.0,
         5.0/1024.0,  7.0/1024.0,  9.0/1024.0,
        11.0/1024.0,
        13.0/1024.0, 15.0/1024.0, 17.0/1024.0,
        19.0/1024.0, 66.0/1024.0, 21.0/1024.0,
        23.0/1024.0, 25.0/1024.0, 27.0/1024.0,
        29.0/1024.0,
        31.0/1024.0, 33.0/1024.0, 35.0/1024.0,
        37.0/1024.0,
    };
    return COEF[i];
  }

  RECEM_HD static constexpr double coeff_classic(int i) {
    constexpr double C = 2.666, F = -0.166, E = -0.0833;
    constexpr double COEF[N] = {
        E,
        E, F, E,
        E,
        E, F, E,
        F, C, F,
        E, F, E,
        E,
        E, F, E,
        E,
    };
    return COEF[i];
  }
};

}
