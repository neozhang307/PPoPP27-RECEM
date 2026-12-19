// Temporal-blocking kernel for the 3D box stencil (radius 1 or 2).
// The backend (REG, TMEM or SMEM) and all tuning parameters are compile-time macros.
#pragma once
#include <cuda_runtime.h>
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <utility>
#include <type_traits>

namespace recem {

enum BufKind   { BUF_TMEM = 0, BUF_SMEM = 1, BUF_REG = 2 };
enum SchedKind { SCHED_SER = 0, SCHED_BAT = 1, SCHED_SERX = 2, SCHED_FUL = 3 };

#ifndef RECEM_FENCE_MODE
#define RECEM_FENCE_MODE 1
#endif
__device__ __forceinline__ void recem_sched_fence() {
#if RECEM_FENCE_MODE == 3 || RECEM_FENCE_MODE == 4
  __syncthreads();
#elif RECEM_FENCE_MODE == 2
  asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
  asm volatile("membar.cta;" ::: "memory");
#else
  asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
#endif
}
template <int N, class P>
__device__ __forceinline__ void recem_opaque_block(P* p) {
#if RECEM_FENCE_MODE == 4
  #pragma unroll
  for (int i = 0; i < N; ++i) {
    if constexpr (std::is_same<P, uint32_t>::value)   asm volatile("" : "+r"(p[i]) :: "memory");
    else if constexpr (std::is_same<P, float>::value) asm volatile("" : "+f"(p[i]) :: "memory");
    else                                              asm volatile("" : "+d"(p[i]) :: "memory");
  }
#else
  (void)p;
#endif
}

#ifndef RECEM_NWARP
#define RECEM_NWARP 4
#endif
static constexpr int NWARP = RECEM_NWARP;
static constexpr int TMEM_MEMBERS = (NWARP + 3) / 4;
static constexpr int LANES = 32;
static_assert(NWARP == 4 || NWARP == 8 || NWARP == 12 || NWARP == 16,
              "RECEM_NWARP: 4 / 8 / 12 / 16.  Must be a multiple of 4 so every "
              "lane quadrant carries the same member count.");
static_assert(NWARP % 4 == 0, "RECEM_NWARP must be a multiple of 4 (quadrant balance)");

#ifndef RECEM_TEMPORAL_UNROLL
#define RECEM_TEMPORAL_UNROLL 1
#endif
#ifndef RECEM_PIPELINE_UNROLL
#define RECEM_PIPELINE_UNROLL 0
#endif
#ifndef RECEM_OPFORM
#define RECEM_OPFORM 0
#endif

#ifndef RECEM_MBAR_INIT_WARPS
#define RECEM_MBAR_INIT_WARPS 2
#endif
static_assert(RECEM_MBAR_INIT_WARPS == 0 || RECEM_MBAR_INIT_WARPS == 2,
              "RECEM_MBAR_INIT_WARPS: 0 = one thread initializes the whole mbarrier pool "
              "(the reference shape), 2 = the same pool split across two warps");

#ifndef RECEM_SKIP_PROLOGUE_WAITS
#define RECEM_SKIP_PROLOGUE_WAITS 1
#endif
static_assert(RECEM_SKIP_PROLOGUE_WAITS == 0 || RECEM_SKIP_PROLOGUE_WAITS == 1,
              "RECEM_SKIP_PROLOGUE_WAITS must be 0 or 1");

#ifndef RECEM_GUARD_RING
#define RECEM_GUARD_RING 1
#endif
static_assert(RECEM_GUARD_RING == 0 || RECEM_GUARD_RING == 1,
              "RECEM_GUARD_RING must be 0 or 1");

#ifndef RECEM_TRIM_CQ_PROLOGUE
#define RECEM_TRIM_CQ_PROLOGUE 0
#endif
static_assert(RECEM_TRIM_CQ_PROLOGUE == 0 || RECEM_TRIM_CQ_PROLOGUE == 1,
              "RECEM_TRIM_CQ_PROLOGUE must be 0 or 1");

#ifndef RECEM_EXACT_MBAR_POOL
#define RECEM_EXACT_MBAR_POOL 0
#endif
static_assert(RECEM_EXACT_MBAR_POOL == 0 || RECEM_EXACT_MBAR_POOL == 1,
              "RECEM_EXACT_MBAR_POOL must be 0 or 1");

constexpr int cmax(int a, int b) { return a > b ? a : b; }
constexpr int cmin(int a, int b) { return a < b ? a : b; }
constexpr int pow2ceil(int x) { int p = 1; while (p < x) p <<= 1; return p; }
constexpr int ring_slots(int A, int T) { return pow2ceil(T >= 3 ? A : 2 * A); }
constexpr int p2floor(int x) { int p = 1; while (p * 2 <= x) p *= 2; return p; }
constexpr int lowbit(int x) { return x & (-x); }
constexpr int ipow(int b, int e) { int r = 1; for (int i = 0; i < e; ++i) r *= b; return r; }
constexpr int roundup(int x, int q) { return ((x + q - 1) / q) * q; }

template <class R> struct rt;
template <> struct rt<float>  { static constexpr int cw = 1;
  static CUtensorMapDataType tma() { return CU_TENSOR_MAP_DATA_TYPE_FLOAT32; } };
template <> struct rt<double> { static constexpr int cw = 2;
  static CUtensorMapDataType tma() { return CU_TENSOR_MAP_DATA_TYPE_FLOAT64; } };

template <int N> __device__ __forceinline__ int modN(int x) {
  if constexpr ((N & (N - 1)) == 0) return x & (N - 1); else return x % N;
}
template <int... Is, class F> __device__ __forceinline__ void unroll_ic(std::integer_sequence<int, Is...>, F&& f) {
  (f(std::integral_constant<int, Is>{}), ...);
}

__device__ __forceinline__ float  recem_fma(float a, float b, float c)    { return fmaf(a, b, c); }
__device__ __forceinline__ double recem_fma(double a, double b, double c) { return fma(a, b, c); }

using P2 = unsigned long long;
__device__ __forceinline__ P2 p2_mk(float lo, float hi) {
  P2 r; asm("mov.b64 %0, {%1,%2};" : "=l"(r) : "f"(lo), "f"(hi)); return r;
}
__device__ __forceinline__ void p2_split(P2 p, float& lo, float& hi) {
  asm("mov.b64 {%0,%1}, %2;" : "=f"(lo), "=f"(hi) : "l"(p));
}
__device__ __forceinline__ P2 p2_bcast(float v) {
  P2 r; asm("mov.b64 %0, {%1,%1};" : "=l"(r) : "f"(v)); return r;
}
__device__ __forceinline__ void p2_fma(P2& a, P2 x, P2 c) {
  asm("fma.rn.f32x2 %0,%1,%2,%0;" : "+l"(a) : "l"(x), "l"(c));
}

template <class REAL, int RAD> struct CoeffSet { REAL v[ipow(2 * RAD + 1, 3)]; };

template <int RAD>
__host__ __device__ constexpr int box_idx(int dz, int dy, int dx) {
  return ((dz + RAD) * (2 * RAD + 1) + (dy + RAD)) * (2 * RAD + 1) + (dx + RAD);
}

__device__ __forceinline__ void mbar_init(uint64_t* mbar) {
  unsigned mi = (unsigned)__cvta_generic_to_shared(mbar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mi));
}
__device__ __forceinline__ void tma_wait_plane(uint64_t* mbar, int b) {
  unsigned mi = (unsigned)__cvta_generic_to_shared(&mbar[b]);
  asm volatile("{\n.reg .pred p;\nLOOP: mbarrier.try_wait.parity.shared.b64 p, [%0], 0;\n      @!p bra LOOP;\n}" :: "r"(mi));
}
template <class REAL>
__device__ __forceinline__ void tma_load_plane(REAL* sm_base, int slot_idx, int mbar_idx, int tile_bytes,
                                               uint64_t* mbar, const CUtensorMap* tmap, int cx, int cy, int cz) {
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    unsigned slot_stride_bytes = (((unsigned)tile_bytes + 127U) / 128U) * 128U;
    unsigned stride_elems = slot_stride_bytes / (unsigned)sizeof(REAL);
    unsigned si = (unsigned)__cvta_generic_to_shared(sm_base + (unsigned)slot_idx * stride_elems);
    unsigned mi = (unsigned)__cvta_generic_to_shared(&mbar[mbar_idx]);
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" :: "r"(mi), "r"(tile_bytes));
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3, %4}], [%5];"
                 :: "r"(si), "l"(tmap), "r"(cx), "r"(cy), "r"(cz), "r"(mi) : "memory");
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(mi));
  }
}
template <class REAL>
inline CUresult recem_tmap(CUtensorMap* tm, const REAL* d_in, int nx, int ny, int nz,
                         int pitch_x_elem, int plane_elem, int tile_x, int tile_y) {
  cuuint64_t gdim[3] = { (cuuint64_t)nx, (cuuint64_t)ny, (cuuint64_t)nz };
  cuuint64_t gstr[2] = { (cuuint64_t)pitch_x_elem * sizeof(REAL), (cuuint64_t)plane_elem * sizeof(REAL) };
  cuuint32_t bdim[3] = { (cuuint32_t)tile_x, (cuuint32_t)tile_y, 1u };
  cuuint32_t estr[3] = { 1u, 1u, 1u };
  return cuTensorMapEncodeTiled(tm, rt<REAL>::tma(), 3, (void*)d_in, gdim, gstr, bdim, estr,
                                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

__device__ __forceinline__ void tm_alloc(uint32_t smem_addr_int, uint32_t ncols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
               :: "r"(smem_addr_int), "r"(ncols) : "memory");
}
__device__ __forceinline__ void tm_dealloc(uint32_t taddr, uint32_t ncols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(taddr), "r"(ncols) : "memory");
}
__device__ __forceinline__ void tm_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tm_wait_st() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void tm_wait_ld() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ uint32_t tm_addr(uint32_t base, uint32_t qbase, uint32_t col) {
  return base + (qbase << 16) + col;
}

template <int W> struct TmOp;
template <> struct TmOp<1> {
  static __device__ __forceinline__ void st(uint32_t a, const uint32_t* v) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};"
                 :: "r"(a), "r"(v[0]) : "memory"); }
  static __device__ __forceinline__ void ld(uint32_t a, uint32_t* v) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
                 : "=r"(v[0]) : "r"(a) : "memory"); }
};
template <> struct TmOp<2> {
  static __device__ __forceinline__ void st(uint32_t a, const uint32_t* v) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x2.b32 [%0], {%1,%2};"
                 :: "r"(a), "r"(v[0]), "r"(v[1]) : "memory"); }
  static __device__ __forceinline__ void ld(uint32_t a, uint32_t* v) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x2.b32 {%0,%1}, [%2];"
                 : "=r"(v[0]), "=r"(v[1]) : "r"(a) : "memory"); }
};
template <> struct TmOp<4> {
  static __device__ __forceinline__ void st(uint32_t a, const uint32_t* v) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};"
                 :: "r"(a), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory"); }
  static __device__ __forceinline__ void ld(uint32_t a, uint32_t* v) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(a) : "memory"); }
};
template <> struct TmOp<8> {
  static __device__ __forceinline__ void st(uint32_t a, const uint32_t* v) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "r"(a), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]),
                    "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]) : "memory"); }
  static __device__ __forceinline__ void ld(uint32_t a, uint32_t* v) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
                   "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]) : "r"(a) : "memory"); }
};
template <> struct TmOp<16> {
  static __device__ __forceinline__ void st(uint32_t a, const uint32_t* v) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
                 "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
                 :: "r"(a), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]),
                    "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]),
                    "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]) : "memory"); }
  static __device__ __forceinline__ void ld(uint32_t a, uint32_t* v) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]),
                   "=r"(v[6]), "=r"(v[7]), "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]),
                   "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]) : "r"(a) : "memory"); }
};
template <> struct TmOp<32> {
  static __device__ __forceinline__ void st(uint32_t a, const uint32_t* v) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
                 "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
                 "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};"
                 :: "r"(a), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]),
                    "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]),
                    "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]), "r"(v[16]), "r"(v[17]),
                    "r"(v[18]), "r"(v[19]), "r"(v[20]), "r"(v[21]), "r"(v[22]), "r"(v[23]),
                    "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]), "r"(v[28]), "r"(v[29]),
                    "r"(v[30]), "r"(v[31]) : "memory"); }
  static __device__ __forceinline__ void ld(uint32_t a, uint32_t* v) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]),
                   "=r"(v[6]), "=r"(v[7]), "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]),
                   "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]), "=r"(v[16]), "=r"(v[17]),
                   "=r"(v[18]), "=r"(v[19]), "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]),
                   "=r"(v[24]), "=r"(v[25]), "=r"(v[26]), "=r"(v[27]), "=r"(v[28]), "=r"(v[29]),
                   "=r"(v[30]), "=r"(v[31]) : "r"(a) : "memory"); }
};

template <int COL, int N, bool ST, int MAXW = 32>
__device__ __forceinline__ void tm_xfer(uint32_t base_addr, uint32_t* v) {
  if constexpr (N > 0) {
    constexpr int al = (COL == 0) ? 32 : cmin(lowbit(COL), 32);
    constexpr int W  = cmin(cmin(p2floor(N), al), MAXW);
    if constexpr (ST) TmOp<W>::st(base_addr + (uint32_t)COL, v);
    else              TmOp<W>::ld(base_addr + (uint32_t)COL, v);
    tm_xfer<COL + W, N - W, ST, MAXW>(base_addr, v + W);
  }
}
template <int OFF, int N, bool ST, int MAXW, int ALIGN>
__device__ __forceinline__ void tm_xfer_off(uint32_t base_addr, uint32_t* v) {
  if constexpr (N > 0) {
    constexpr int al = (OFF == 0) ? ALIGN : cmin(cmin(lowbit(OFF), ALIGN), 32);
    constexpr int W  = cmin(cmin(p2floor(N), al), MAXW);
    if constexpr (ST) TmOp<W>::st(base_addr + (uint32_t)OFF, v);
    else              TmOp<W>::ld(base_addr + (uint32_t)OFF, v);
    tm_xfer_off<OFF + W, N - W, ST, MAXW, ALIGN>(base_addr, v + W);
  }
}

__device__ __forceinline__ void pack_words(uint32_t* w, float v)  { w[0] = __float_as_uint(v); }
__device__ __forceinline__ void pack_words(uint32_t* w, double v) {
  w[0] = (uint32_t)__double2loint(v); w[1] = (uint32_t)__double2hiint(v);
}
__device__ __forceinline__ void unpack_words(const uint32_t* w, float& v)  { v = __uint_as_float(w[0]); }
__device__ __forceinline__ void unpack_words(const uint32_t* w, double& v) {
  v = __hiloint2double((int)w[1], (int)w[0]);
}

template <class REAL, int RAD, int T, int RTX, int RTY, int RTZ, int BUFK>
struct BufTraits {
  static constexpr int CW    = rt<REAL>::cw;
  static constexpr int PBUF  = 2 * RAD;
  static constexpr int F     = RTX * RTY;
  static constexpr int A     = RTZ - 2 * RAD;
  using Pay = typename std::conditional<BUFK == BUF_TMEM, uint32_t, REAL>::type;
  static constexpr int NPAY  = (BUFK == BUF_TMEM) ? PBUF * F * CW : PBUF * F;
  static constexpr int NCOLS = T * PBUF * F * CW;
  static constexpr int TIERW = PBUF * F * CW;
};

template <class REAL, int RAD, int RTX, int RTY, int RTZ, class Pay>
__device__ __forceinline__ void pack_park(const REAL (&w)[RTY][RTZ][RTX], Pay* p) {
  constexpr int PBUF = 2 * RAD, A = RTZ - 2 * RAD, CW = rt<REAL>::cw;
  #pragma unroll
  for (int c = 0; c < RTX; ++c)
    #pragma unroll
    for (int q = 0; q < RTY; ++q)
      #pragma unroll
      for (int s = 0; s < PBUF; ++s) {
        const int idx = (c * RTY + q) * PBUF + s;
        if constexpr (std::is_same<Pay, uint32_t>::value) pack_words(p + idx * CW, w[q][A + s][c]);
        else                                              p[idx] = w[q][A + s][c];
      }
}
template <class REAL, int RAD, int RTX, int RTY, int RTZ, class Pay>
__device__ __forceinline__ void unpack_restore(const Pay* p, REAL (&w)[RTY][RTZ][RTX]) {
  constexpr int PBUF = 2 * RAD, CW = rt<REAL>::cw;
  #pragma unroll
  for (int c = 0; c < RTX; ++c)
    #pragma unroll
    for (int q = 0; q < RTY; ++q)
      #pragma unroll
      for (int s = 0; s < PBUF; ++s) {
        const int idx = (c * RTY + q) * PBUF + s;
        if constexpr (std::is_same<Pay, uint32_t>::value) unpack_words(p + idx * CW, w[q][s][c]);
        else                                              w[q][s][c] = p[idx];
      }
}

template <class REAL, int RAD, int RTX, int RTY, int RTZ, class Pay>
__device__ __forceinline__ void pack_park(const P2 (&w)[RTY][RTZ][1], Pay* p) {
  constexpr int PBUF = 2 * RAD, A = RTZ - 2 * RAD, CW = rt<REAL>::cw;
  static_assert(RTX == 2 && sizeof(REAL) == 4, "packed carrier: RTX=2, fp32");
  #pragma unroll
  for (int q = 0; q < RTY; ++q)
    #pragma unroll
    for (int s = 0; s < PBUF; ++s) {
      float v0, v1; p2_split(w[q][A + s][0], v0, v1);
      const int i0 = (0 * RTY + q) * PBUF + s, i1 = (1 * RTY + q) * PBUF + s;
      if constexpr (std::is_same<Pay, uint32_t>::value) {
        pack_words(p + i0 * CW, v0); pack_words(p + i1 * CW, v1);
      } else { p[i0] = v0; p[i1] = v1; }
    }
}
template <class REAL, int RAD, int RTX, int RTY, int RTZ, class Pay>
__device__ __forceinline__ void unpack_restore(const Pay* p, P2 (&w)[RTY][RTZ][1]) {
  constexpr int PBUF = 2 * RAD, CW = rt<REAL>::cw;
  static_assert(RTX == 2 && sizeof(REAL) == 4, "packed carrier: RTX=2, fp32");
  #pragma unroll
  for (int q = 0; q < RTY; ++q)
    #pragma unroll
    for (int s = 0; s < PBUF; ++s) {
      const int i0 = (0 * RTY + q) * PBUF + s, i1 = (1 * RTY + q) * PBUF + s;
      float v0, v1;
      if constexpr (std::is_same<Pay, uint32_t>::value) {
        unpack_words(p + i0 * CW, v0); unpack_words(p + i1 * CW, v1);
      } else { v0 = p[i0]; v1 = p[i1]; }
      w[q][s][0] = p2_mk(v0, v1);
    }
}

template <class REAL, int RAD, int T, int RTX, int RTY, int RTZ, int BUFK,
          int SCHEDK, int LEAD, int ZSEG, int TMW, int MINCTA>
__global__ void __launch_bounds__(LANES* NWARP, MINCTA)
recem_stencil(const REAL* __restrict__ arg_in, REAL* __restrict__ arg_out,
            int pitch, int plane, int nx, int ny, int nz,
            const __grid_constant__ CUtensorMap tmap,
            const __grid_constant__ CoeffSet<REAL, RAD> coeff) {
  using BT = BufTraits<REAL, RAD, T, RTX, RTY, RTZ, BUFK>;
  using Pay = typename BT::Pay;
  constexpr int CW    = rt<REAL>::cw;
  constexpr int A     = RTZ - 2 * RAD;
  constexpr int PBUF  = 2 * RAD;
  constexpr int NPAY  = BT::NPAY;
  constexpr int TIERW = BT::TIERW;
  constexpr int TILE_X = LANES * RTX, TILE_Y = NWARP * RTY;
  constexpr int ER   = RAD * T;
  constexpr int SX   = (TILE_X - 2 * RAD * T) & ~3;
  constexpr int SY   = TILE_Y - 2 * RAD * T;
  constexpr int CQ_SLOTS = LEAD + A;
  constexpr int CQ_ELEMS = TILE_X * TILE_Y;
  constexpr int RING_CHUNK = 2 * RAD * TILE_X;
  constexpr int RING_SLOT  = (NWARP + (RECEM_GUARD_RING ? 2 : 0)) * RING_CHUNK;
  constexpr int RING_SLOTS = ring_slots(A, T);
  constexpr int WARM_RAMP = 2 * RAD * T;
  constexpr int POOL = RECEM_EXACT_MBAR_POOL
                     ? ((ZSEG + WARM_RAMP + A - 1) / A) * A + LEAD
                     : ZSEG + WARM_RAMP + LEAD + A + 8;
  constexpr int TM_ALLOC = pow2ceil(cmax(32, BT::NCOLS * TMEM_MEMBERS));
  constexpr int TM_COLALIGN = cmin(lowbit(BT::TIERW), 32);
  constexpr bool IS_BAT   = (SCHEDK == SCHED_BAT);
  constexpr bool STRICT   = (SCHEDK == SCHED_SERX);
  constexpr bool ROLLT    = (RECEM_TEMPORAL_UNROLL == 0);
  constexpr bool ONE_BODY = (RECEM_PIPELINE_UNROLL == 0);
  constexpr int NT = (2 * RAD + 1) * (2 * RAD + 1);
  constexpr int NP = NT / 2;
  constexpr int EW = RTX + 2 * RAD;
  constexpr int EH = RTY + 2 * RAD;
  constexpr bool PACK2 = (RECEM_OPFORM == 4);
  using CT = typename std::conditional<PACK2, P2, REAL>::type;
  constexpr int CX = PACK2 ? 1 : RTX;
  constexpr bool VECST = PACK2 && (RTX == 2) && (((RAD * T) & 1) == 0)
                      && ((TILE_X & 1) == 0);

  static_assert(T >= 2 && T <= 8, "T must be in [2,8]");
  static_assert(RAD >= 1 && RAD <= 2,
                "RECEM_RAD: the box family is restricted to 1 (27pt) and 2 (125pt).  At rad3 the "
                "kernel is a pure FMA wall (~73 GC*st/s class), so it poses no placement "
                "question.");
  static_assert(RECEM_OPFORM == 0 || RECEM_OPFORM == 4,
                "RECEM_OPFORM: 0 = balanced per-slice pairwise trees (promoted form), "
                "4 = packed-chained f32x2 on native pair carriers.  1/2/3 are RESERVED slots.");
  static_assert(RECEM_OPFORM != 4 || (RAD == 1 && RTX == 2 && sizeof(REAL) == 4),
                "RECEM_OPFORM=4 packs the RTX=2 x-cells of ONE lane into an fp32 pair and issues "
                "the 27 rad1 taps as 27 fma.rn.f32x2 -> it requires RAD=1, RTX=2, fp32.");
  static_assert(SCHEDK != SCHED_FUL,
                "SCHED=FUL is a RESERVED slot: box PORTS star's V-FUL when the parallel "
                "implementation lands; it does not invent one.");
  static_assert(TMW >= 8 && TMW <= 32 && (TMW & (TMW - 1)) == 0,
                "RECEM_TM_SHAPE_NUM must be 8/16/32 (multiplicity law: never park narrower than x8)");
  static_assert(MINCTA >= 1 && MINCTA <= 8, "launch_bounds min CTAs/SM out of range");
  static_assert(RTZ >= 2 * RAD + 1, "config error: RTZ <= 2*RAD leaves no computable plane");
  static_assert(!ROLLT || BUFK != BUF_REG, "RECEM_TEMPORAL_UNROLL=0 (rolled tier loop) with BUF=REG would index the register array\n"
                "    at runtime => forced to local memory (spill).  The rolled tier loop is TMEM/SMEM only;\n"
                "    use RECEM_TEMPORAL_UNROLL=1 (the default) with BUF=REG.");
  static_assert(RTY >= RAD, "y-halo reaches at most one warp: need RTY >= RAD");
  static_assert(SX > 0 && SY > 0, "config error: tile erosion exhausts the tile (RAD*T too large)");
  static_assert(LEAD >= RTZ, "CQ prefetch lead must clear the window span");
  static_assert((CQ_ELEMS * (int)sizeof(REAL)) % 128 == 0,
                "CQ slot stride: the TMA writes slots at a 128 B-aligned stride, so the plane "
                "footprint must be a multiple of 128 B for the scalar read address to match.");
  static_assert(BUFK != BUF_TMEM || TM_ALLOC <= 256, "TMEM headroom-unit law: alloc <= 256 (1 CTA/SM), <=128 for 2");
  static_assert(BUFK != BUF_TMEM || BT::NCOLS * TMEM_MEMBERS <= 512, "TMEM per-lane capacity");

  const int _lane = (int)threadIdx.x;
  const int _wy   = (int)threadIdx.y;
  const int bxS = blockIdx.x * SX, byS = blockIdx.y * SY;
  const int gy0 = byS + RTY * _wy;
  const int z_start = blockIdx.z * ZSEG + RAD - 2 * RAD;
  const int z_end   = min(z_start + ZSEG + 2 * RAD * T, nz - RAD);
  const bool blk_interior = (bxS + TILE_X - 1 <= nx - 1) && (byS + TILE_Y - 1 <= ny - 1) &&
                            (z_start + ZSEG + 2 * RAD * T <= nz - RAD);

  extern __shared__ __align__(128) char smem_raw[];
  REAL* sm_cq = reinterpret_cast<REAL*>(smem_raw);
  REAL* rings = reinterpret_cast<REAL*>(smem_raw + (size_t)CQ_SLOTS * CQ_ELEMS * sizeof(REAL));
  REAL* sm_buf = reinterpret_cast<REAL*>(smem_raw + (size_t)CQ_SLOTS * CQ_ELEMS * sizeof(REAL)
                                         + (size_t)(T - 1) * RING_SLOTS * RING_SLOT * sizeof(REAL));
  __shared__ uint64_t mbar[POOL];
  __shared__ uint32_t s_tmem_base;

  if constexpr (RECEM_MBAR_INIT_WARPS == 2) {
    if (_wy < 2)
      for (int i = _wy * LANES + _lane; i < POOL; i += 2 * LANES) mbar_init(&mbar[i]);
  } else {
    if (threadIdx.x == 0 && threadIdx.y == 0)
      for (int i = 0; i < POOL; ++i) mbar_init(&mbar[i]);
  }
  if constexpr (BUFK == BUF_TMEM) {
    if (_wy == 0) {
      tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tmem_base), (uint32_t)TM_ALLOC);
      tm_relinquish();
    }
  }
  __syncthreads();
  const uint32_t tm_base  = (BUFK == BUF_TMEM) ? s_tmem_base : 0u;
  const uint32_t tm_qbase = (uint32_t)(_wy & 3) * 32u;
  const uint32_t tm_mcol  = (TMEM_MEMBERS == 1) ? 0u : (uint32_t)((_wy >> 2) * BT::NCOLS);
  const uint32_t tm_cbase = tm_addr(tm_base, tm_qbase, tm_mcol);

  Pay rbuf[(BUFK == BUF_REG) ? T * NPAY : 1];
  Pay lz[IS_BAT ? NPAY : 1];

  auto buf_park = [&](int tier, const Pay* p) {
    if constexpr (BUFK == BUF_TMEM) {
      uint32_t tmp[NPAY];
      #pragma unroll
      for (int i = 0; i < NPAY; ++i) tmp[i] = p[i];
      tm_xfer_off<0, NPAY, true, TMW, TM_COLALIGN>(tm_cbase + (uint32_t)(tier * TIERW), tmp);
    } else if constexpr (BUFK == BUF_SMEM) {
      #pragma unroll
      for (int i = 0; i < NPAY; ++i) sm_buf[((_wy * T + tier) * NPAY + i) * LANES + _lane] = p[i];
    } else {
      #pragma unroll
      for (int i = 0; i < NPAY; ++i) rbuf[tier * NPAY + i] = p[i];
    }
  };
  auto buf_restore_issue = [&](int tier, Pay* p) {
    if constexpr (BUFK == BUF_TMEM) {
      tm_xfer_off<0, NPAY, false, TMW, TM_COLALIGN>(tm_cbase + (uint32_t)(tier * TIERW), p);
    } else if constexpr (BUFK == BUF_SMEM) {
      #pragma unroll
      for (int i = 0; i < NPAY; ++i) p[i] = sm_buf[((_wy * T + tier) * NPAY + i) * LANES + _lane];
    } else {
      #pragma unroll
      for (int i = 0; i < NPAY; ++i) p[i] = rbuf[tier * NPAY + i];
    }
  };
  auto buf_wait_park    = [&]() { if constexpr (BUFK == BUF_TMEM) tm_wait_st(); };
  auto buf_wait_restore = [&]() { if constexpr (BUFK == BUF_TMEM) tm_wait_ld(); };
  auto buf_wait_merged  = [&]() { if constexpr (BUFK == BUF_TMEM) { tm_wait_ld(); tm_wait_st(); } };

  auto zclamp = [&](int z) { return z < 0 ? 0 : (z > nz - 1 ? nz - 1 : z); };
  #pragma unroll
  for (int m = (RECEM_TRIM_CQ_PROLOGUE ? 2 * RAD : 0); m < LEAD; ++m) {
    tma_load_plane<REAL>(sm_cq, modN<CQ_SLOTS>(m), m, CQ_ELEMS * (int)sizeof(REAL), mbar,
                         &tmap, bxS, byS, zclamp(z_start - RAD + m));
  }
  if constexpr (RECEM_SKIP_PROLOGUE_WAITS == 0) {
    #pragma unroll
    for (int m = 0; m < RTZ; ++m) tma_wait_plane(mbar, m);
  }

  {
    Pay z[NPAY];
    #pragma unroll
    for (int i = 0; i < NPAY; ++i) z[i] = Pay(0);
    if constexpr (ROLLT) {
      #pragma unroll 1
      for (int t = 0; t < T; ++t) buf_park(t, z);
    } else {
      unroll_ic(std::make_integer_sequence<int, T>{},
                [&](auto t_ic) { buf_park(decltype(t_ic)::value, z); });
    }
    buf_wait_park();
  }
  if constexpr (IS_BAT) buf_restore_issue(0, lz);

  int cur = 0, slot_base = 0;

  auto zstep = [&](int gz, int k_step, bool WARM, bool ZG, bool CLAMP) {
    #pragma unroll
    for (int j = 0; j < A; ++j) {
      tma_load_plane<REAL>(sm_cq, modN<CQ_SLOTS>(cur + LEAD + j), cur + LEAD + j,
                           CQ_ELEMS * (int)sizeof(REAL), mbar, &tmap,
                           bxS, byS, zclamp(gz - RAD + LEAD + j));
    }
    #pragma unroll
    for (int j = 0; j < A; ++j) tma_wait_plane(mbar, cur + 2 * RAD + j);

    CT fresh[RTY][A][CX];

    auto tier_body = [&](int tier) {
      const int TIER = tier;
      const int NEXT = (tier + 1 == T) ? 0 : tier + 1;
      CT acc[RTY][RTZ][CX];
      CT inp[RTY][A][CX];
      REAL* rg = rings + (tier == 0 ? 0 : (tier - 1) * (RING_SLOTS * RING_SLOT));

      if constexpr (IS_BAT) {
        buf_wait_merged();
        unpack_restore<REAL, RAD, RTX, RTY, RTZ>(lz, acc);
      } else {
        if constexpr (STRICT) recem_sched_fence();
        Pay land[NPAY];
        buf_restore_issue(TIER, land);
        buf_wait_restore();
        if constexpr (STRICT) { recem_sched_fence(); recem_opaque_block<NPAY>(land); }
        unpack_restore<REAL, RAD, RTX, RTY, RTZ>(land, acc);
      }

      #pragma unroll
      for (int q = 0; q < RTY; ++q)
        #pragma unroll
        for (int j = 0; j < A; ++j)
          #pragma unroll
          for (int c = 0; c < CX; ++c) acc[q][2 * RAD + j][c] = CT(0);

      if (tier == 0) {
        #pragma unroll
        for (int q = 0; q < RTY; ++q)
          #pragma unroll
          for (int j = 0; j < A; ++j) {
            const size_t sb = (size_t)modN<CQ_SLOTS>(cur + 2 * RAD + j) * CQ_ELEMS
                              + (size_t)(RTY * _wy + q) * TILE_X + RTX * _lane;
            if constexpr (PACK2) {
              inp[q][j][0] = p2_mk(sm_cq[sb], sm_cq[sb + 1]);
            } else {
              #pragma unroll
              for (int c = 0; c < RTX; ++c) inp[q][j][c] = sm_cq[sb + c];
            }
          }
      } else {
        #pragma unroll
        for (int q = 0; q < RTY; ++q)
          #pragma unroll
          for (int j = 0; j < A; ++j)
            #pragma unroll
            for (int c = 0; c < CX; ++c) inp[q][j][c] = fresh[q][j][c];
      }

      CT yhN[RAD][A][CX], yhS[RAD][A][CX];
      if (tier == 0) {
        #pragma unroll
        for (int k = 0; k < RAD; ++k)
          #pragma unroll
          for (int p = 0; p < A; ++p) {
            const size_t sl = (size_t)modN<CQ_SLOTS>(cur + 2 * RAD + p) * CQ_ELEMS;
            const int rN = min(max(RTY * _wy - 1 - k, 0), TILE_Y - 1);
            const int rS = min(max(RTY * _wy + RTY + k, 0), TILE_Y - 1);
            const size_t aN = sl + (size_t)rN * TILE_X + RTX * _lane;
            const size_t aS = sl + (size_t)rS * TILE_X + RTX * _lane;
            if constexpr (PACK2) {
              yhN[k][p][0] = p2_mk(sm_cq[aN], sm_cq[aN + 1]);
              yhS[k][p][0] = p2_mk(sm_cq[aS], sm_cq[aS + 1]);
            } else {
              #pragma unroll
              for (int c = 0; c < RTX; ++c) {
                yhN[k][p][c] = sm_cq[aN + c];
                yhS[k][p][c] = sm_cq[aS + c];
              }
            }
          }
      } else {
        #pragma unroll
        for (int p = 0; p < A; ++p) {
          REAL* rs = rg + (size_t)modN<RING_SLOTS>(slot_base + p) * RING_SLOT;
          #pragma unroll
          for (int k = 0; k < RAD; ++k) {
            const int pub_w = _wy + (RECEM_GUARD_RING ? 1 : 0);
            const int bN = pub_w * RING_CHUNK + k * TILE_X + RTX * _lane;
            const int bS = pub_w * RING_CHUNK + (RAD + k) * TILE_X + RTX * _lane;
            if constexpr (PACK2) {
              float n0, n1, s0, s1;
              p2_split(inp[k][p][0], n0, n1);
              p2_split(inp[RTY - RAD + k][p][0], s0, s1);
              rs[bN] = n0; rs[bN + 1] = n1;
              rs[bS] = s0; rs[bS + 1] = s1;
            } else {
              #pragma unroll
              for (int c = 0; c < RTX; ++c) {
                rs[bN + c] = inp[k][p][c];
                rs[bS + c] = inp[RTY - RAD + k][p][c];
              }
            }
          }
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < A; ++p) {
          REAL* rs = rg + (size_t)modN<RING_SLOTS>(slot_base + p) * RING_SLOT;
          #pragma unroll
          for (int k = 0; k < RAD; ++k) {
            const int iN = (_wy - 1 + (RECEM_GUARD_RING ? 1 : 0)) * RING_CHUNK
                         + (RAD + (RAD - 1 - k)) * TILE_X + RTX * _lane;
            const int iS = (_wy + 1 + (RECEM_GUARD_RING ? 1 : 0)) * RING_CHUNK
                         + k * TILE_X + RTX * _lane;
            auto rd = [&](int i) {
              if constexpr (RECEM_GUARD_RING) return rs[i];
              else return rs[min(max(i, 0), RING_SLOT - 1)];
            };
            if constexpr (PACK2) {
              yhN[k][p][0] = p2_mk(rd(iN), rd(iN + 1));
              yhS[k][p][0] = p2_mk(rd(iS), rd(iS + 1));
            } else {
              #pragma unroll
              for (int c = 0; c < RTX; ++c) {
                yhN[k][p][c] = rd(iN + c);
                yhS[k][p][c] = rd(iS + c);
              }
            }
          }
        }
      }

      #pragma unroll
      for (int p = 0; p < A; ++p) {
        if constexpr (PACK2) {
          P2 e2[EH][2 * RAD + 1];
          #pragma unroll
          for (int r = 0; r < EH; ++r) {
            const P2 own = (r == 0)        ? yhN[0][p][0]
                         : (r == EH - 1)   ? yhS[0][p][0]
                                           : inp[r - 1][p][0];
            float o0v, o1v; p2_split(own, o0v, o1v);
            const float wv = __shfl_up_sync(0xffffffffu, o1v, 1);
            const float ev = __shfl_down_sync(0xffffffffu, o0v, 1);
            e2[r][0] = p2_mk(wv, o0v);
            e2[r][1] = own;
            e2[r][2] = p2_mk(o1v, ev);
          }
          #pragma unroll
          for (int q = 0; q < RTY; ++q)
            #pragma unroll
            for (int dzi = 0; dzi < 2 * RAD + 1; ++dzi) {
              const int m = RAD + p - (dzi - RAD);
              #pragma unroll
              for (int i = 0; i < NT; ++i)
                p2_fma(acc[q][m][0], e2[q + i / (2 * RAD + 1)][i % (2 * RAD + 1)],
                       p2_bcast(coeff.v[dzi * NT + i]));
            }
        } else {
        REAL ext[EH][EW];
        #pragma unroll
        for (int q = 0; q < RTY; ++q)
          #pragma unroll
          for (int c = 0; c < RTX; ++c) ext[q + RAD][RAD + c] = inp[q][p][c];
        #pragma unroll
        for (int k = 0; k < RAD; ++k)
          #pragma unroll
          for (int c = 0; c < RTX; ++c) {
            ext[RAD - 1 - k][RAD + c]   = yhN[k][p][c];
            ext[RTY + RAD + k][RAD + c] = yhS[k][p][c];
          }
        #pragma unroll
        for (int r = 0; r < EH; ++r)
          #pragma unroll
          for (int d = 1; d <= RAD; ++d) {
            const int delta = (d + RTX - 1) / RTX;
            const int cwl = RTX * delta - d;
            const int cel = RTX - 1 + d - RTX * delta;
            ext[r][RAD - d]           = __shfl_up_sync(0xffffffffu, ext[r][RAD + cwl], delta);
            ext[r][RAD + RTX - 1 + d] = __shfl_down_sync(0xffffffffu, ext[r][RAD + cel], delta);
          }

        #pragma unroll
        for (int q = 0; q < RTY; ++q)
          #pragma unroll
          for (int c = 0; c < RTX; ++c)
            #pragma unroll
            for (int dzi = 0; dzi < 2 * RAD + 1; ++dzi) {
              const int dz = dzi - RAD;
              const int m = RAD + p - dz;
              REAL pr[NP];
              #pragma unroll
              for (int i = 0; i < NP; ++i) {
                const int t0 = 2 * i, t1 = 2 * i + 1;
                pr[i] = coeff.v[dzi * NT + t0]
                      * ext[q + t0 / (2 * RAD + 1)][c + t0 % (2 * RAD + 1)];
                pr[i] = recem_fma(coeff.v[dzi * NT + t1],
                                ext[q + t1 / (2 * RAD + 1)][c + t1 % (2 * RAD + 1)], pr[i]);
              }
              REAL last = coeff.v[dzi * NT + (NT - 1)] * ext[q + 2 * RAD][c + 2 * RAD];
              #pragma unroll
              for (int w = 1; w < NP; w <<= 1)
                #pragma unroll
                for (int i = 0; i + w < NP; i += 2 * w) pr[i] = pr[i] + pr[i + w];
              acc[q][m][c] = acc[q][m][c] + (pr[0] + last);
            }
        }

        bool en_p = true;
        if (tier == T - 1) {
          if (WARM) en_p = en_p && (k_step + p >= WARM_RAMP);
          if (ZG)   en_p = en_p && (gz + p < z_end);
        }
        if (en_p) {
          const int P = gz - RAD * (T - 1) + p;
          #pragma unroll
          for (int q = 0; q < RTY; ++q) {
            if (tier < T - 1) {
              #pragma unroll
              for (int c = 0; c < CX; ++c) fresh[q][p][c] = acc[q][p][c];
              continue;
            }
            if constexpr (VECST) {
              const int trow = RTY * _wy + q, tcol0 = RTX * _lane;
              bool wr = (tcol0 >= RAD * T) && (tcol0 + 1 <= TILE_X - 1 - RAD * T) &&
                        (trow >= RAD * T) && (trow <= TILE_Y - 1 - RAD * T);
              if (CLAMP) wr = wr && (bxS + tcol0 < nx - RAD * T) && (gy0 + q < ny - RAD * T);
              if (wr)
                *reinterpret_cast<P2*>(&arg_out[(long)P * plane + (long)(gy0 + q) * pitch
                                                + (bxS + tcol0)]) = acc[q][p][0];
              continue;
            }
            REAL cell[RTX];
            if constexpr (PACK2) {
              p2_split(acc[q][p][0], cell[0], cell[1]);
            } else {
              #pragma unroll
              for (int c = 0; c < CX; ++c) cell[c] = (REAL)acc[q][p][c];
            }
            #pragma unroll
            for (int c = 0; c < RTX; ++c) {
              const int trow = RTY * _wy + q, tcol = RTX * _lane + c;
              bool wr = (tcol >= RAD * T) && (tcol <= TILE_X - 1 - RAD * T) &&
                        (trow >= RAD * T) && (trow <= TILE_Y - 1 - RAD * T);
              if (CLAMP) wr = wr && (bxS + tcol < nx - RAD * T) && (gy0 + q < ny - RAD * T);
              if (wr) arg_out[(long)P * plane + (long)(gy0 + q) * pitch + (bxS + tcol)] = cell[c];
            }
          }
        }
      }

      {
        Pay pk[NPAY];
        pack_park<REAL, RAD, RTX, RTY, RTZ>(acc, pk);
        if constexpr (STRICT) recem_sched_fence();
        buf_park(TIER, pk);
        if constexpr (IS_BAT) {
          buf_restore_issue(NEXT, lz);
        } else {
          buf_wait_park();
          if constexpr (STRICT) recem_sched_fence();
        }
      }
    };

    if constexpr (ROLLT) {
      #pragma unroll 1
      for (int tier = 0; tier < T; ++tier) tier_body(tier);
    } else {
      unroll_ic(std::make_integer_sequence<int, T>{},
                [&](auto tier_ic) { tier_body(decltype(tier_ic)::value); });
    }

    slot_base += A; cur += A;
  };

  constexpr int NWARM = (WARM_RAMP + A - 1) / A;
  if constexpr (ONE_BODY) {
    #pragma unroll 1
    for (int gz = z_start; gz < z_end; gz += A) zstep(gz, gz - z_start, true, true, true);
  } else if (blk_interior) {
    int gz = z_start;
    #pragma unroll 1
    for (int m = 0; m < NWARM && gz < z_end; ++m, gz += A) zstep(gz, gz - z_start, true, true, false);
    for (; gz + A <= z_end; gz += A) zstep(gz, gz - z_start, false, false, false);
    for (; gz < z_end; gz += A)      zstep(gz, gz - z_start, false, true, false);
  } else {
    for (int gz = z_start; gz < z_end; gz += A) zstep(gz, gz - z_start, true, true, true);
  }

  if constexpr (BUFK == BUF_TMEM) {
    tm_wait_st(); tm_wait_ld();
    __syncthreads();
    if (_wy == 0) tm_dealloc(tm_base, (uint32_t)TM_ALLOC);
  }
}

#define RECEM_CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
  std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(2);} } while(0)
#define RECEM_DRV(x) do { CUresult _r = (x); if (_r != CUDA_SUCCESS) { const char* s = nullptr; \
  cuGetErrorString(_r, &s); std::fprintf(stderr, "DRV %s:%d: %s\n", __FILE__, __LINE__, s ? s : "?"); std::exit(2);} } while(0)

template <class REAL, int RAD, int T, int RTX, int RTY, int RTZ, int BUFK, int SCHEDK,
          int LEAD, int ZSEG, int TMW = 32, int MINCTA = 2>
struct Cfg {
  using BT = BufTraits<REAL, RAD, T, RTX, RTY, RTZ, BUFK>;
  static constexpr int CW = rt<REAL>::cw;
  static constexpr int A = RTZ - 2 * RAD, PBUF = 2 * RAD, S = RAD;
  static constexpr int TILE_X = LANES * RTX, TILE_Y = NWARP * RTY;
  static constexpr int ER = RAD * T;
  static constexpr int SX = (TILE_X - 2 * RAD * T) & ~3, SY = TILE_Y - 2 * RAD * T;
  static constexpr int CQ_SLOTS = LEAD + A, CQ_ELEMS = TILE_X * TILE_Y;
  static constexpr int RING_CHUNK = 2 * RAD * TILE_X;
  static constexpr int RING_SLOT = (NWARP + (RECEM_GUARD_RING ? 2 : 0)) * RING_CHUNK;
  static constexpr int RING_SLOTS = ring_slots(A, T);
  static constexpr int NPAY = BT::NPAY, TM_COLS = BT::NCOLS, TIERW = BT::TIERW;
  static constexpr int TM_ALLOC = pow2ceil(cmax(32, TM_COLS * TMEM_MEMBERS));
  static constexpr int WARM_RAMP = 2 * RAD * T;
  static constexpr int POOL = RECEM_EXACT_MBAR_POOL
                            ? ((ZSEG + WARM_RAMP + A - 1) / A) * A + LEAD
                            : ZSEG + WARM_RAMP + LEAD + A + 8;
  static constexpr int NT = (2 * RAD + 1) * (2 * RAD + 1), NCOEF = NT * (2 * RAD + 1);
  static size_t smem_bytes() {
    size_t b = (size_t)CQ_SLOTS * CQ_ELEMS * sizeof(REAL)
             + (size_t)(T - 1) * RING_SLOTS * RING_SLOT * sizeof(REAL);
    if (BUFK == BUF_SMEM) b += (size_t)NWARP * T * NPAY * LANES * sizeof(REAL);
    return b;
  }
};

inline bool recem_pitch_ok(int pitch, size_t elem) {
  return ((long)pitch * (long)elem) % 16 == 0;
}
inline bool recem_vecst_ok(const void* out, int pitch, int plane, int nx, int er) {
  return ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u)
      && (((pitch | plane) & 1) == 0)
      && (((nx - er) & 1) == 0);
}

template <class REAL, int RAD, int T, int RTX, int RTY, int RTZ, int BUFK, int SCHEDK,
          int LEAD, int ZSEG, int TMW = 32, int MINCTA = 2>
void recem_launch(const REAL* in, REAL* out, int pitch, int plane, int nx, int ny, int nz,
                int smem_pad, cudaStream_t stream, const CoeffSet<REAL, RAD>& cf) {
  using C = Cfg<REAL, RAD, T, RTX, RTY, RTZ, BUFK, SCHEDK, LEAD, ZSEG, TMW, MINCTA>;
  auto K = recem_stencil<REAL, RAD, T, RTX, RTY, RTZ, BUFK, SCHEDK, LEAD, ZSEG, TMW, MINCTA>;
  if constexpr (RECEM_OPFORM == 4 && RTX == 2 && ((RAD * T) & 1) == 0) {
    if (!recem_vecst_ok(out, pitch, plane, nx, RAD * T)) {
      std::fprintf(stderr, "CONFIG ERROR: vectorised pair-store precondition violated "
                   "(out=%p pitch=%d plane=%d nx=%d er=%d) - this shape is not storable as "
                   "aligned fp32 pairs; rebuild without RECEM_OPFORM=4\n",
                   (const void*)out, pitch, plane, nx, RAD * T);
      std::exit(2);
    }
  }
  dim3 block(LANES, NWARP, 1);
  dim3 grid((nx - 2 * RAD * T + C::SX - 1) / C::SX,
            (ny - 2 * RAD * T + C::SY - 1) / C::SY,
            (nz - 2 * RAD * T + ZSEG - 1) / ZSEG);
  CUtensorMap tmap{};
  RECEM_DRV(recem_tmap<REAL>(&tmap, in, nx, ny, nz, pitch, plane, C::TILE_X, C::TILE_Y));
  int real = (int)C::smem_bytes();
  int smem = smem_pad < real ? real : smem_pad;
  RECEM_CK(cudaFuncSetAttribute(K, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  K<<<grid, block, smem, stream>>>(in, out, pitch, plane, nx, ny, nz, tmap, cf);
}

template <class REAL, int RAD, int T, int RTX, int RTY, int RTZ, int BUFK, int SCHEDK,
          int LEAD, int ZSEG, int TMW = 32, int MINCTA = 2>
void recem_report(int smem_pad) {
  using C = Cfg<REAL, RAD, T, RTX, RTY, RTZ, BUFK, SCHEDK, LEAD, ZSEG, TMW, MINCTA>;
  auto K = recem_stencil<REAL, RAD, T, RTX, RTY, RTZ, BUFK, SCHEDK, LEAD, ZSEG, TMW, MINCTA>;
  const char* bn[] = { "TMEM", "SMEM", "REG" };
  const char* sn[] = { "V-SER", "V-BAT", "V-SER-STRICT", "V-FUL(reserved)" };
  int real = (int)C::smem_bytes(); int smem = smem_pad < real ? real : smem_pad;
  RECEM_CK(cudaFuncSetAttribute(K, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cudaFuncAttributes fa; RECEM_CK(cudaFuncGetAttributes(&fa, K));
  int occ = 0; RECEM_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, K, LANES * NWARP, smem));
  std::printf("config: REAL=%s RAD=%d T=%d RT=%dx%dx%d BUF=%s SCHED=%s LEAD=%d ZSEG=%d "
              "TM_SHAPE_NUM=x%d MINCTA=%d FENCE=%d | NWARP=%d TEMPORAL_UNROLL=%d PIPELINE_UNROLL=%d OPFORM=%d\n",
              sizeof(REAL) == 4 ? "f32" : "f64", RAD, T, RTX, RTY, RTZ, bn[BUFK], sn[SCHEDK], LEAD, ZSEG,
              TMW, MINCTA, RECEM_FENCE_MODE, NWARP, RECEM_TEMPORAL_UNROLL, RECEM_PIPELINE_UNROLL, RECEM_OPFORM);
  std::printf("derived: A=%d S=%d P_buf=%d F=%d cw=%d TM_COLS=%d(x%d members)=%d TM_ALLOC=%d "
              "tile=%dx%d SX=%d SY=%d warm_ramp=%d coeffs=%d threads=%d\n",
              C::A, C::S, C::PBUF, RTX * RTY, C::CW, C::TM_COLS, TMEM_MEMBERS,
              C::TM_COLS * TMEM_MEMBERS, C::TM_ALLOC, C::TILE_X, C::TILE_Y,
              C::SX, C::SY, C::WARM_RAMP, C::NCOEF, LANES * NWARP);
  std::printf("smem: CQ=%d slots x %d B, ring=%d slots x %d B x %d, park=%zu B, dyn=%d B, static=%zu B\n",
              C::CQ_SLOTS, (int)(C::CQ_ELEMS * sizeof(REAL)), C::RING_SLOTS,
              (int)(C::RING_SLOT * sizeof(REAL)), T - 1,
              (size_t)(BUFK == BUF_SMEM ? NWARP * T * C::NPAY * LANES * sizeof(REAL) : 0), smem,
              (size_t)fa.sharedSizeBytes);
  const int regs_a = 65536 / (((fa.numRegs + 7) / 8 * 8) * (LANES * NWARP));
  const size_t tot = (size_t)smem + (size_t)fa.sharedSizeBytes;
  const size_t totg = ((tot + 8191) / 8192) * 8192;
  const int smem_a = (int)(233472 / (totg ? totg : 1));
  const int tmem_a = (BUFK != BUF_TMEM) ? 8 : (480 / C::TM_ALLOC);
  const int model = cmin(cmin(regs_a, smem_a), cmin(tmem_a, 16));
  std::printf("occupancy: regs/thread=%d local(spill)=%zu B | accounts CTAs/SM: reg=%d smem=%d "
              "tmem=%d -> MODEL=%d  (API=%d; API is 1 for any tcgen05 kernel - artifact)\n",
              fa.numRegs, (size_t)fa.localSizeBytes, regs_a, smem_a, tmem_a, model, occ);

  const int FPC   = 2 * C::NCOEF;
  const int NPAIR = C::NT / 2;
  const int ICELL = (2 * RAD + 1) * (3 * NPAIR + 2);
  const double rho = (double)(C::TILE_X * C::TILE_Y) / (double)(C::SX * C::SY);
  std::printf("box-axis: taps=%d FPC=%d instr/cell(o0)=%d (chain floor %d) slices=%d taps/slice=%d "
              "shuffles/plane=%d ext=%dx%d | RING_SLOTS=%d (derived min) ring_B=%d | "
              "erosion SX=%d SY=%d rho=%.4f\n",
              C::NCOEF, FPC, ICELL, C::NCOEF, 2 * RAD + 1, C::NT,
              2 * RAD * (RTY + 2 * RAD), RTY + 2 * RAD, RTX + 2 * RAD,
              C::RING_SLOTS,
              (int)((size_t)(T - 1) * C::RING_SLOTS * C::RING_SLOT * sizeof(REAL)),
              C::SX, C::SY, rho);
  if (BUFK == BUF_TMEM) {
    char buf[128]; int o = 0, off = 0, rem = C::NPAY, minw = 32, npieces = 0;
    const int ALIGN = cmin(lowbit(C::TIERW), 32);
    while (rem > 0) {
      const int al = (off == 0) ? ALIGN : cmin(cmin(lowbit(off), ALIGN), 32);
      const int w  = cmin(cmin(p2floor(rem), al), TMW);
      o += std::snprintf(buf + o, sizeof(buf) - o, "%sx%d", npieces ? "+" : "", w);
      minw = cmin(minw, w); off += w; rem -= w; ++npieces;
    }
    std::printf("tm-shape: words/lane/tier=%d(=P_buf*F*cw) tier_stride=%d align=%d -> %s "
                "(%d piece%s, min=x%d) %s\n",
                C::NPAY, C::TIERW, ALIGN, buf, npieces, npieces == 1 ? "" : "s", minw,
                minw >= 8 ? "OK (>=x8 floor)"
                          : "*** FLAG: below the x8 multiplicity floor (v3 parking-poison tax) ***");
  }
  {
    const int thr = LANES * NWARP, r8 = (fa.numRegs + 7) / 8 * 8;
    const int rmax1 = (65536 / thr) / 8 * 8;
    std::printf("reg-file account: threads=%d regs=%d ceil8=%d -> %d*%d=%d of 65536 (%s; "
                "cap for 1 CTA = %d raw / %d after 8-reg granularity) | spills=%zu B %s\n",
                thr, fa.numRegs, r8, r8, thr, r8 * thr, r8 * thr <= 65536 ? "FITS" : "OVER",
                65536 / thr, rmax1, (size_t)fa.localSizeBytes,
                fa.localSizeBytes ? "*** VOID-R (spill: number not quotable) ***" : "(0 spills)");
    if (BUFK == BUF_TMEM) {
      std::printf("tm-members: %d member(s) x %d cols = %d claimed -> alloc %d; "
                  "warp w -> quadrant 32*(w%%4), columns [%d*(w/4), +%d)\n",
                  TMEM_MEMBERS, C::TM_COLS, C::TM_COLS * TMEM_MEMBERS, C::TM_ALLOC,
                  C::TM_COLS, C::TM_COLS);
    }
  }
  std::printf("accounts: 1-reg=%d 2-tmem=%d(alloc %d) 3-smem=%d(%zu B) 5-geom=%s -> CTAs/SM=%d, "
              "warps/SM=%d\n",
              regs_a, tmem_a, C::TM_ALLOC, smem_a, totg,
              (C::SX > 0 && C::SY > 0) ? "OK" : "VOID-G", model, model * NWARP);
}

}
