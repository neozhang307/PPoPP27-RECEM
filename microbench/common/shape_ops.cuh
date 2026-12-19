// TMEM allocation and tcgen05.ld / tcgen05.st wrappers used by the microbenchmarks.
#pragma once
#include <cstdint>

__device__ __forceinline__ uint32_t tm_addr(uint32_t base, uint32_t lane,
                                            uint32_t col) {
  return base + (lane << 16) + col;
}
__device__ __forceinline__ void tm_alloc(uint32_t smem_addr, uint32_t ncols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
               :: "r"(smem_addr), "r"(ncols) : "memory");
}
__device__ __forceinline__ void tm_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
               ::: "memory");
}
__device__ __forceinline__ void tm_dealloc(uint32_t base, uint32_t ncols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
               :: "r"(base), "r"(ncols) : "memory");
}
__device__ __forceinline__ void tm_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tm_wait_st() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tm_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tm_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ uint64_t tm_clock64() {
  uint64_t c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c)); return c;
}

#define O1(v)  "=r"(v[0])
#define O2(v)  O1(v), "=r"(v[1])
#define O4(v)  O2(v), "=r"(v[2]), "=r"(v[3])
#define O8(v)  O4(v), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
#define O16(v) O8(v), "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), \
               "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15])
#define O32(v) O16(v), "=r"(v[16]), "=r"(v[17]), "=r"(v[18]), "=r"(v[19]), \
               "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]), \
               "=r"(v[24]), "=r"(v[25]), "=r"(v[26]), "=r"(v[27]), \
               "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31])
#define I1(v)  "r"(v[0])
#define I2(v)  I1(v), "r"(v[1])
#define I4(v)  I2(v), "r"(v[2]), "r"(v[3])
#define I8(v)  I4(v), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7])
#define I16(v) I8(v), "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), \
               "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15])
#define I32(v) I16(v), "r"(v[16]), "r"(v[17]), "r"(v[18]), "r"(v[19]), \
               "r"(v[20]), "r"(v[21]), "r"(v[22]), "r"(v[23]), \
               "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]), \
               "r"(v[28]), "r"(v[29]), "r"(v[30]), "r"(v[31])
#define R1  "{%0}"
#define R2  "{%0,%1}"
#define R4  "{%0,%1,%2,%3}"
#define R8  "{%0,%1,%2,%3,%4,%5,%6,%7}"
#define R16 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define R32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define S1  "{%1}"
#define S2  "{%1,%2}"
#define S4  "{%1,%2,%3,%4}"
#define S8  "{%1,%2,%3,%4,%5,%6,%7,%8}"
#define S16 "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16}"
#define S32 "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16," \
            "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32}"

#define DEF_LD(NAME, SHAPE, NR, RL, OL, AI)                                   \
  __device__ __forceinline__ void NAME(uint32_t a, uint32_t v[NR]) {          \
    asm volatile("tcgen05.ld.sync.aligned." SHAPE ".b32 " RL ", [%" #AI "];"  \
                 : OL(v) : "r"(a) : "memory");                                \
  }
#define DEF_ST(NAME, SHAPE, NR, SL, IL)                                       \
  __device__ __forceinline__ void NAME(uint32_t a, const uint32_t v[NR]) {    \
    asm volatile("tcgen05.st.sync.aligned." SHAPE ".b32 [%0], " SL ";"        \
                 :: "r"(a), IL(v) : "memory");                                \
  }

DEF_LD(ld_32x32b_x1,  "32x32b.x1",  1,  R1,  O1,  1)
DEF_LD(ld_32x32b_x2,  "32x32b.x2",  2,  R2,  O2,  2)
DEF_LD(ld_32x32b_x4,  "32x32b.x4",  4,  R4,  O4,  4)
DEF_LD(ld_32x32b_x8,  "32x32b.x8",  8,  R8,  O8,  8)
DEF_LD(ld_32x32b_x16, "32x32b.x16", 16, R16, O16, 16)
DEF_LD(ld_32x32b_x32, "32x32b.x32", 32, R32, O32, 32)
DEF_ST(st_32x32b_x1,  "32x32b.x1",  1,  S1,  I1)
DEF_ST(st_32x32b_x2,  "32x32b.x2",  2,  S2,  I2)
DEF_ST(st_32x32b_x4,  "32x32b.x4",  4,  S4,  I4)
DEF_ST(st_32x32b_x8,  "32x32b.x8",  8,  S8,  I8)
DEF_ST(st_32x32b_x16, "32x32b.x16", 16, S16, I16)
DEF_ST(st_32x32b_x32, "32x32b.x32", 32, S32, I32)

DEF_LD(ld_16x64b_x1,  "16x64b.x1",  1,  R1,  O1,  1)
DEF_LD(ld_16x64b_x2,  "16x64b.x2",  2,  R2,  O2,  2)
DEF_LD(ld_16x64b_x4,  "16x64b.x4",  4,  R4,  O4,  4)
DEF_LD(ld_16x64b_x8,  "16x64b.x8",  8,  R8,  O8,  8)
DEF_LD(ld_16x64b_x16, "16x64b.x16", 16, R16, O16, 16)
DEF_ST(st_16x64b_x1,  "16x64b.x1",  1,  S1,  I1)
DEF_ST(st_16x64b_x2,  "16x64b.x2",  2,  S2,  I2)
DEF_ST(st_16x64b_x4,  "16x64b.x4",  4,  S4,  I4)
DEF_ST(st_16x64b_x8,  "16x64b.x8",  8,  S8,  I8)
DEF_ST(st_16x64b_x16, "16x64b.x16", 16, S16, I16)

DEF_LD(ld_16x128b_x1, "16x128b.x1", 2,  R2,  O2,  2)
DEF_LD(ld_16x128b_x2, "16x128b.x2", 4,  R4,  O4,  4)
DEF_LD(ld_16x128b_x8, "16x128b.x8", 16, R16, O16, 16)
DEF_ST(st_16x128b_x1, "16x128b.x1", 2,  S2,  I2)
DEF_ST(st_16x128b_x2, "16x128b.x2", 4,  S4,  I4)
DEF_ST(st_16x128b_x8, "16x128b.x8", 16, S16, I16)

DEF_LD(ld_16x256b_x1, "16x256b.x1", 4,  R4,  O4,  4)
DEF_LD(ld_16x256b_x2, "16x256b.x2", 8,  R8,  O8,  8)
DEF_LD(ld_16x256b_x4, "16x256b.x4", 16, R16, O16, 16)
DEF_ST(st_16x256b_x1, "16x256b.x1", 4,  S4,  I4)
DEF_ST(st_16x256b_x2, "16x256b.x2", 8,  S8,  I8)
DEF_ST(st_16x256b_x4, "16x256b.x4", 16, S16, I16)

template <int OFF>
__device__ __forceinline__ void ld_16x32bx2_x1(uint32_t a, uint32_t v[1]) {
  asm volatile("tcgen05.ld.sync.aligned.16x32bx2.x1.b32 {%0}, [%1], %2;"
               : O1(v) : "r"(a), "n"(OFF) : "memory");
}
template <int OFF>
__device__ __forceinline__ void ld_16x32bx2_x2(uint32_t a, uint32_t v[2]) {
  asm volatile("tcgen05.ld.sync.aligned.16x32bx2.x2.b32 {%0,%1}, [%2], %3;"
               : O2(v) : "r"(a), "n"(OFF) : "memory");
}
template <int OFF>
__device__ __forceinline__ void ld_16x32bx2_x4(uint32_t a, uint32_t v[4]) {
  asm volatile("tcgen05.ld.sync.aligned.16x32bx2.x4.b32 " R4 ", [%4], %5;"
               : O4(v) : "r"(a), "n"(OFF) : "memory");
}
template <int OFF>
__device__ __forceinline__ void ld_16x32bx2_x8(uint32_t a, uint32_t v[8]) {
  asm volatile("tcgen05.ld.sync.aligned.16x32bx2.x8.b32 " R8 ", [%8], %9;"
               : O8(v) : "r"(a), "n"(OFF) : "memory");
}
template <int OFF>
__device__ __forceinline__ void ld_16x32bx2_x16(uint32_t a, uint32_t v[16]) {
  asm volatile("tcgen05.ld.sync.aligned.16x32bx2.x16.b32 " R16 ", [%16], %17;"
               : O16(v) : "r"(a), "n"(OFF) : "memory");
}
template <int OFF>
__device__ __forceinline__ void ld_16x32bx2_x32(uint32_t a, uint32_t v[32]) {
  asm volatile("tcgen05.ld.sync.aligned.16x32bx2.x32.b32 " R32 ", [%32], %33;"
               : O32(v) : "r"(a), "n"(OFF) : "memory");
}
template <int OFF>
__device__ __forceinline__ void st_16x32bx2_x1(uint32_t a, const uint32_t v[1]) {
  asm volatile("tcgen05.st.sync.aligned.16x32bx2.x1.b32 [%0], %2, {%1};"
               :: "r"(a), I1(v), "n"(OFF) : "memory");
}
template <int OFF>
__device__ __forceinline__ void st_16x32bx2_x2(uint32_t a, const uint32_t v[2]) {
  asm volatile("tcgen05.st.sync.aligned.16x32bx2.x2.b32 [%0], %3, {%1,%2};"
               :: "r"(a), I2(v), "n"(OFF) : "memory");
}
template <int OFF>
__device__ __forceinline__ void st_16x32bx2_x4(uint32_t a, const uint32_t v[4]) {
  asm volatile("tcgen05.st.sync.aligned.16x32bx2.x4.b32 [%0], %5, " S4 ";"
               :: "r"(a), I4(v), "n"(OFF) : "memory");
}
template <int OFF>
__device__ __forceinline__ void st_16x32bx2_x8(uint32_t a, const uint32_t v[8]) {
  asm volatile("tcgen05.st.sync.aligned.16x32bx2.x8.b32 [%0], %9, " S8 ";"
               :: "r"(a), I8(v), "n"(OFF) : "memory");
}
template <int OFF>
__device__ __forceinline__ void st_16x32bx2_x16(uint32_t a, const uint32_t v[16]) {
  asm volatile("tcgen05.st.sync.aligned.16x32bx2.x16.b32 [%0], %17, " S16 ";"
               :: "r"(a), I16(v), "n"(OFF) : "memory");
}
template <int OFF>
__device__ __forceinline__ void st_16x32bx2_x32(uint32_t a, const uint32_t v[32]) {
  asm volatile("tcgen05.st.sync.aligned.16x32bx2.x32.b32 [%0], %33, " S32 ";"
               :: "r"(a), I32(v), "n"(OFF) : "memory");
}

__host__ __device__ __forceinline__ uint32_t enc_rc(uint32_t row, uint32_t col) {
  return 0xE5000000u | (row << 9) | col;
}
__host__ __device__ __forceinline__ uint32_t enc_lr(uint32_t lane, uint32_t reg) {
  return 0xC3000000u | (lane << 9) | reg;
}
__host__ __device__ __forceinline__ uint32_t pattern(uint32_t row, uint32_t col) {
  return 0x9e3779b9u * (row + 1u) ^ 0x7f4a7c15u * (col + 3u) ^ 0xa5c31e27u;
}
