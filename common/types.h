// Stencil shape enumeration used by stencils/3dpoisson/config.h.
#pragma once

#if defined(__CUDACC__)
#define RECEM_HD __host__ __device__
#else
#define RECEM_HD
#endif

namespace recem {

enum class Shape { Star, Box, Poisson };

}
