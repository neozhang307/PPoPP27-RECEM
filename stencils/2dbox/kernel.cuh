// Temporal-blocking kernel for the 2D box stencil.
// The backend (REG, TMEM or SMEM) and all tuning parameters are compile-time macros.
#pragma once
#include <cuda_runtime.h>
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstddef>
#include <utility>
#include <type_traits>

namespace recem {

enum BufKind   { BUF_TMEM = 0, BUF_SMEM = 1, BUF_REG = 2 };
enum SchedKind { SCHED_SER = 0, SCHED_BAT = 1, SCHED_SERX = 2, SCHED_FUL = 3 };

template <int FENCE_MODE>
__device__ __forceinline__ void recem_sched_fence() {
  if constexpr (FENCE_MODE == 3 || FENCE_MODE == 4) {
    __syncthreads();
  } else if constexpr (FENCE_MODE == 2) {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    asm volatile("membar.cta;" ::: "memory");
  } else {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
  }
}
template <int N, int FENCE_MODE, class P>
__device__ __forceinline__ void recem_opaque_block(P* p) {
  if constexpr (FENCE_MODE == 4) {
    #pragma unroll
    for (int i = 0; i < N; ++i) {
      if constexpr (std::is_same<P, uint32_t>::value)   asm volatile("" : "+r"(p[i]) :: "memory");
      else if constexpr (std::is_same<P, float>::value) asm volatile("" : "+f"(p[i]) :: "memory");
      else                                              asm volatile("" : "+d"(p[i]) :: "memory");
    }
  } else {
    (void)p;
  }
}
template <int N, class P>
__device__ __forceinline__ void recem_pin_block(P* p) {
  #pragma unroll
  for (int i = 0; i < N; ++i) {
    if constexpr (std::is_same<P, uint32_t>::value)   asm volatile("" : "+r"(p[i]) :: "memory");
    else if constexpr (std::is_same<P, float>::value) asm volatile("" : "+f"(p[i]) :: "memory");
    else                                              asm volatile("" : "+d"(p[i]) :: "memory");
  }
}

static constexpr int LANES = 32;

constexpr int cmax(int a, int b) { return a > b ? a : b; }
constexpr int cmin(int a, int b) { return a < b ? a : b; }
constexpr int pow2ceil(int x) { int p = 1; while (p < x) p <<= 1; return p; }
constexpr int ring_slots(int A, int T) { return pow2ceil(T >= 3 ? A : 2 * A); }
constexpr int p2floor(int x) { int p = 1; while (p * 2 <= x) p *= 2; return p; }
constexpr int lowbit(int x) { return x & (-x); }

template <int NWARP_, int FENCE_MODE_, int TEMPORAL_UNROLL_, int PIPELINE_UNROLL_, int OPFORM_,
          int RING_POISON_ = 0, int SEAM_POISON_ = 0, int BUF_POISON_ = 0, int PARK_ALIAS_ = 0,
          int RAMP_STAR_ = 0, int CQ_POISON_ = 0, int ORIGIN_STAR_ = 0>
struct Knobs {
  static constexpr int RAMP_STAR = RAMP_STAR_;
  static constexpr int ORIGIN_STAR = ORIGIN_STAR_;
  static constexpr int CQ_POISON = CQ_POISON_;
  static constexpr int NWARP      = NWARP_;
  static constexpr int FENCE_MODE = FENCE_MODE_;
  static constexpr int TEMPORAL_UNROLL  = TEMPORAL_UNROLL_;
  static constexpr int PIPELINE_UNROLL = PIPELINE_UNROLL_;
  static constexpr int OPFORM     = OPFORM_;
  static constexpr int RING_POISON = RING_POISON_;
  static constexpr int SEAM_POISON = SEAM_POISON_;
  static constexpr int BUF_POISON  = BUF_POISON_;
  static constexpr int PARK_ALIAS  = PARK_ALIAS_;
  static constexpr int MEMBERS    = (NWARP_ + 3) / 4;
  static_assert(NWARP == 4 || NWARP == 8 || NWARP == 12 || NWARP == 16,
                "RECEM_NWARP: 4 / 8 / 12 / 16.  Must be a multiple of 4 so every TMEM lane "
                "quadrant carries the same member count.");
  static_assert(FENCE_MODE >= 1 && FENCE_MODE <= 4, "RECEM_FENCE_MODE must be 1..4");
  static_assert(OPFORM == 0 || OPFORM == 4,
                "RECEM_OPFORM: 0 = the reference row-scatter body, 4 = the packed-FFMA2 "
                "row-scatter body.  1/2/3 are "
                "RESERVED slots: o1/o2 were STAR tap groupings and have no meaning in box.");
};
using KnobsDefault = Knobs<4, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0>;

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
__device__ __forceinline__ float p2_sel(P2 p, int h) {
  float lo, hi; p2_split(p, lo, hi); return h ? hi : lo;
}

template <class REAL, int RAD> struct CoeffSet { REAL v[(2 * RAD + 1) * (2 * RAD + 1)]; };

__device__ __forceinline__ void mbar_init(uint64_t* mbar) {
  unsigned mi = (unsigned)__cvta_generic_to_shared(mbar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mi));
}
__device__ __forceinline__ void tma_wait_row(uint64_t* mbar, int b) {
  unsigned mi = (unsigned)__cvta_generic_to_shared(&mbar[b]);
  asm volatile("{\n.reg .pred p;\nLOOP: mbarrier.try_wait.parity.shared.b64 p, [%0], 0;\n      @!p bra LOOP;\n}" :: "r"(mi));
}
template <class REAL, int NBOX, int BOXW>
__device__ __forceinline__ void tma_load_row(REAL* sm_base, int slot_idx, int mbar_idx, int row_bytes,
                                             uint64_t* mbar, const CUtensorMap* tmap, int cx, int cy) {
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    unsigned slot_stride_bytes = (((unsigned)row_bytes + 127U) / 128U) * 128U;
    unsigned stride_elems = slot_stride_bytes / (unsigned)sizeof(REAL);
    unsigned mi = (unsigned)__cvta_generic_to_shared(&mbar[mbar_idx]);
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" :: "r"(mi), "r"(row_bytes));
    #pragma unroll
    for (int b = 0; b < NBOX; ++b) {
      unsigned si = (unsigned)__cvta_generic_to_shared(sm_base + (unsigned)slot_idx * stride_elems
                                                       + (unsigned)b * BOXW);
      int cxb = cx + b * BOXW;
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                   " [%0], [%1, {%2, %3}], [%4];"
                   :: "r"(si), "l"(tmap), "r"(cxb), "r"(cy), "r"(mi) : "memory");
    }
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(mi));
  }
}
template <class REAL>
inline CUresult recem_tmap(CUtensorMap* tm, const REAL* d_in, int nx, int ny,
                         int pitch_x_elem, int boxw) {
  cuuint64_t gdim[2] = { (cuuint64_t)nx, (cuuint64_t)ny };
  cuuint64_t gstr[1] = { (cuuint64_t)pitch_x_elem * sizeof(REAL) };
  cuuint32_t bdim[2] = { (cuuint32_t)boxw, 1u };
  cuuint32_t estr[2] = { 1u, 1u };
  return cuTensorMapEncodeTiled(tm, rt<REAL>::tma(), 2, (void*)d_in, gdim, gstr, bdim, estr,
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
template <int NW, int BUFKV, class P>
__device__ __forceinline__ void recem_wait_st_pin(P* src) {
  if constexpr (BUFKV == BUF_TMEM) { tm_wait_st(); recem_pin_block<NW, P>(src); }
  else { (void)src; }
}
template <int NW, int BUFKV, class P>
__device__ __forceinline__ void recem_wait_merged_pin(P* src) {
  if constexpr (BUFKV == BUF_TMEM) { tm_wait_ld(); tm_wait_st(); recem_pin_block<NW, P>(src); }
  else { (void)src; }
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

template <class REAL, int RAD, int T, int RTX, int RTY, int BUFK>
struct BufTraits {
  static constexpr int CW    = rt<REAL>::cw;
  static constexpr int PBUF  = 2 * RAD;
  static constexpr int A     = RTY;
  static constexpr int RTW   = 2 * RAD + RTY;
  static constexpr int F     = RTX;
  using Pay = typename std::conditional<BUFK == BUF_TMEM, uint32_t, REAL>::type;
  static constexpr int NPAY  = (BUFK == BUF_TMEM) ? PBUF * F * CW : PBUF * F;
  static constexpr int NCOLS = T * PBUF * F * CW;
  static constexpr int TIERW = PBUF * F * CW;
  static constexpr int PARK_SEG = T * NPAY * LANES;
};

template <class REAL, int RAD, int RTX, int RTW, class Pay>
__device__ __forceinline__ void pack_park(const REAL (&w)[RTW][RTX], Pay* p) {
  constexpr int PBUF = 2 * RAD, A = RTW - 2 * RAD, CW = rt<REAL>::cw;
  #pragma unroll
  for (int c = 0; c < RTX; ++c)
    #pragma unroll
    for (int s = 0; s < PBUF; ++s) {
      const int idx = c * PBUF + s;
      if constexpr (std::is_same<Pay, uint32_t>::value) pack_words(p + idx * CW, w[A + s][c]);
      else                                              p[idx] = w[A + s][c];
    }
}
template <class REAL, int RAD, int RTX, int RTW, class Pay, int POISON = 0>
__device__ __forceinline__ void unpack_restore(const Pay* p, REAL (&w)[RTW][RTX]) {
  constexpr int PBUF = 2 * RAD, CW = rt<REAL>::cw;
  if constexpr (POISON) (void)p;
  #pragma unroll
  for (int c = 0; c < RTX; ++c)
    #pragma unroll
    for (int s = 0; s < PBUF; ++s) {
      const int idx = c * PBUF + s;
      if constexpr (POISON)                                  w[s][c] = REAL(0);
      else if constexpr (std::is_same<Pay, uint32_t>::value) unpack_words(p + idx * CW, w[s][c]);
      else                                                   w[s][c] = p[idx];
    }
}

template <class REAL, int RAD, int RTX, int RTW, class Pay>
__device__ __forceinline__ void pack_park(const P2 (&w)[RTW][RTX / 2], Pay* p) {
  constexpr int PBUF = 2 * RAD, A = RTW - 2 * RAD, CW = rt<REAL>::cw;
  static_assert(sizeof(REAL) == 4 && RTX % 2 == 0, "packed carrier: fp32 and even RTX");
  #pragma unroll
  for (int j = 0; j < RTX / 2; ++j)
    #pragma unroll
    for (int s = 0; s < PBUF; ++s) {
      float v0, v1; p2_split(w[A + s][j], v0, v1);
      const int i0 = (2 * j) * PBUF + s, i1 = (2 * j + 1) * PBUF + s;
      if constexpr (std::is_same<Pay, uint32_t>::value) {
        pack_words(p + i0 * CW, v0); pack_words(p + i1 * CW, v1);
      } else { p[i0] = v0; p[i1] = v1; }
    }
}
template <class REAL, int RAD, int RTX, int RTW, class Pay, int POISON = 0>
__device__ __forceinline__ void unpack_restore(const Pay* p, P2 (&w)[RTW][RTX / 2]) {
  constexpr int PBUF = 2 * RAD, CW = rt<REAL>::cw;
  static_assert(sizeof(REAL) == 4 && RTX % 2 == 0, "packed carrier: fp32 and even RTX");
  if constexpr (POISON) (void)p;
  #pragma unroll
  for (int j = 0; j < RTX / 2; ++j)
    #pragma unroll
    for (int s = 0; s < PBUF; ++s) {
      const int i0 = (2 * j) * PBUF + s, i1 = (2 * j + 1) * PBUF + s;
      float v0, v1;
      if constexpr (POISON)                                 { v0 = 0.f; v1 = 0.f; }
      else if constexpr (std::is_same<Pay, uint32_t>::value) { unpack_words(p + i0 * CW, v0);
                                                              unpack_words(p + i1 * CW, v1); }
      else                                                  { v0 = p[i0]; v1 = p[i1]; }
      w[s][j] = p2_mk(v0, v1);
    }
}

template <class REAL, int RAD, int T, int RTX, int RTY, int BUFK, int SCHEDK,
          int LEAD, int YSEG, int TMW, int MINCTA, class KN>
__global__ void __launch_bounds__(LANES* KN::NWARP, MINCTA)
recem_stencil(const REAL* __restrict__ arg_in, REAL* __restrict__ arg_out,
            int pitch, int nx, int ny,
            const __grid_constant__ CUtensorMap tmap,
            const __grid_constant__ CoeffSet<REAL, RAD> coeff) {
  using BT = BufTraits<REAL, RAD, T, RTX, RTY, BUFK>;
  using Pay = typename BT::Pay;
  constexpr int NWARP        = KN::NWARP;
  constexpr int TMEM_MEMBERS = KN::MEMBERS;
  constexpr int CW    = rt<REAL>::cw;
  constexpr int A     = RTY;
  constexpr int RTW   = 2 * RAD + RTY;
  constexpr int PBUF  = 2 * RAD;
  constexpr int NPAY  = BT::NPAY;
  constexpr int TIERW = BT::TIERW;
  static_assert(NPAY  == ((BUFK == BUF_TMEM) ? PBUF * RTX * CW : PBUF * RTX),
                "park payload account: NPAY = P_buf*RTX (REAL media) or P_buf*RTX*cw (TMEM words)");
  static_assert(TIERW == PBUF * RTX * CW, "park columns-per-tier account: TIERW = P_buf*RTX*cw");
  constexpr int WARP_X = LANES * RTX;
  constexpr int TILE_X = NWARP * WARP_X;
  constexpr int SX = (TILE_X - 2 * RAD * T) & ~3;
  constexpr int CQ_SLOTS = LEAD + A;
  constexpr int CQ_ELEMS = TILE_X;
  constexpr int RING_CHUNK = 2 * RAD;
  constexpr int RING_SLOT  = NWARP * RING_CHUNK;
  constexpr int RING_SLOTS = ring_slots(A, T);
  constexpr int RAMP = KN::RAMP_STAR ? 2 * RAD * (T - 1)
                                     : 2 * RAD * T;
  constexpr int POOL = YSEG + 2 * RAD * T + LEAD + A + 8;
  constexpr int TM_ALLOC = pow2ceil(cmax(32, BT::NCOLS * TMEM_MEMBERS));
  constexpr int TM_COLALIGN = cmin(lowbit(BT::TIERW), 32);
  constexpr int BOXW = cmin(TILE_X, 256);
  constexpr int NBOX = TILE_X / BOXW;
  constexpr bool IS_BAT   = (SCHEDK == SCHED_BAT);
  constexpr bool IS_FUL   = (SCHEDK == SCHED_FUL);
  constexpr bool SERFAM   = (SCHEDK == SCHED_SER || SCHEDK == SCHED_SERX);
  constexpr bool STRICT   = (SCHEDK == SCHED_SERX);
  constexpr int NLZ = IS_FUL ? T : 1;
  constexpr int NPK = IS_FUL ? T : 1;
  constexpr bool ROLLT    = (KN::TEMPORAL_UNROLL == 0);
  constexpr bool ONE_BODY = (KN::PIPELINE_UNROLL == 0);
  constexpr bool PACK2 = (KN::OPFORM == 4);
  using CT = typename std::conditional<PACK2, P2, REAL>::type;
  constexpr int CX = PACK2 ? RTX / 2 : RTX;
  static_assert(!PACK2 || sizeof(REAL) == 4,
                "RECEM_OPFORM=4 issues fma.rn.f32x2 (SASS FFMA2), a PACKED fp32 op: there is no f64 "
                "equivalent, so o4 is fp32-only.  Build the f64 row with RECEM_OPFORM=0.");
  static_assert(!PACK2 || (RTX % 2) == 0,
                "RECEM_OPFORM=4 pairs the x-cells of ONE lane (cells 2j, 2j+1) into an fp32 pair, so "
                "RTX must be EVEN (the even-RTX pairing law; 3dbox fixed RTX=2, 2D generalises it).");

  static_assert(T >= 2 && T <= 16, "T must be in [2,16]");
  static_assert(SCHEDK == SCHED_SER || SCHEDK == SCHED_SERX ||
                SCHEDK == SCHED_BAT || SCHEDK == SCHED_FUL,
                "RECEM_SCHED must be 0 (V-SER) / 1 (V-BAT) / 2 (V-SER-STRICT) / 3 (V-FUL)");
  static_assert(TMW >= 8 && TMW <= 32 && (TMW & (TMW - 1)) == 0,
                "RECEM_TM_SHAPE_NUM must be 8/16/32 (multiplicity law: never park narrower than x8)");
  static_assert(MINCTA >= 1 && MINCTA <= 8, "launch_bounds min CTAs/SM out of range");
  static_assert(RTY >= 1, "config error: RTY (= the stream advance A) must be >= 1");
  static_assert(!ROLLT || BUFK != BUF_REG, "RECEM_TEMPORAL_UNROLL=0 (rolled tier loop) with BUF=REG would index the register array\n"
                "    at runtime => forced to local memory (spill).  The rolled tier loop is TMEM/SMEM only;\n"
                "    use RECEM_TEMPORAL_UNROLL=1 (the default) with BUF=REG.");
  static_assert(!IS_FUL || !ROLLT,
                "RECEM_SCHED=3 (V-FUL) with RECEM_TEMPORAL_UNROLL=0 (rolled tier loop) would index the T landing zones at "
                "runtime => the whole pipeline state spills to local memory.  Unroll the tiers.");
  static_assert(WARP_X >= RAD, "x-halo reaches at most one warp: need 32*RTX >= RAD");
  static_assert(SX > 0, "config error: x-tile erosion 2*RAD*T exhausts the CTA row span (VOID-G)");
  static_assert(TILE_X % BOXW == 0, "TMA row must split into whole BOXW boxes");
  static_assert((int)(BOXW * sizeof(REAL)) % 16 == 0, "TMA innermost box bytes must be 16B-multiple");
  static_assert(LEAD >= RTW, "CQ prefetch lead must clear the window span (see LEAD semantics)");
  static_assert(LEAD == RTW,
                "[BOX] prologue invariant: LEAD must equal RTW (=2*RAD+RTY). LEAD > RTW issues "
                "prologue TMA rows that a short segment may never wait (trap 2 / O-06 class in the "
                "prologue). Raising LEAD requires guarding the prologue issue loop by consumability "
                "first; CQ residency is a deliberate placement lever, not a default.");
  static_assert(YSEG % A == 0, "YSEG must be a whole number of visits (A rows each)");
  static_assert(YSEG + 2 * RAD * T + LEAD + A <= POOL,
                "mbarrier pool too small for the worst-case stream length (see POOL derivation; "
                "[BOX] the segment stream is YSEG + 2*R*T rows, not YSEG + 2*R*(T-1))");
  static_assert(BUFK != BUF_TMEM || BT::NCOLS * TMEM_MEMBERS <= 512,
                "TMEM per-lane CAPACITY: M*NCOLS = (NWARP/4)*T*2R*RTX*cw exceeds the 512 columns "
                "of one lane.  Drop RTX, drop NWARP, or segment the "
                "allocation (TM_NSEG).");
  static_assert(BUFK != BUF_TMEM || TM_ALLOC <= 256,
                "TMEM HEADROOM law: pow2ceil(M*NCOLS) > 256, i.e. the allocation would be 512 "
                "columns = the WHOLE per-lane TMEM (exact fill).  Forbidden by the trap registry "
                "(leave >= one 32-column unit free); never relaxed.  VOID cell: record it.");
  static_assert(BUFK != BUF_TMEM || (TM_ALLOC >= 32 && (TM_ALLOC & (TM_ALLOC - 1)) == 0),
                "tcgen05.alloc law: column count must be a power of 2 in [32,512]");
  static_assert(BUFK != BUF_TMEM || BT::NCOLS * TMEM_MEMBERS <= TM_ALLOC,
                "member disjointness: the M member column ranges must fit inside the allocation");
  static_assert(TMEM_MEMBERS == NWARP / 4,
                "member law M = NWARP/4 (NWARP is asserted a multiple of 4 in Knobs)");

  const int _lane = (int)threadIdx.x;
  const int _w    = (int)threadIdx.y;
  const int bxS   = blockIdx.x * SX;
  const int wx0   = _w * WARP_X;
  const int tcol0 = wx0 + RTX * _lane;
  const int y_start = blockIdx.y * YSEG + RAD - (KN::ORIGIN_STAR ? 0 : 2 * RAD);
  const int y_end   = min(y_start + YSEG + 2 * RAD * T, ny - RAD);
  const bool blk_interior = (bxS + TILE_X - 1 <= nx - 1) &&
                            (y_start + YSEG + 2 * RAD * T <= ny - RAD);

  extern __shared__ __align__(128) char smem_raw[];
  REAL* sm_cq = reinterpret_cast<REAL*>(smem_raw);
  REAL* rings = reinterpret_cast<REAL*>(smem_raw + (size_t)CQ_SLOTS * CQ_ELEMS * sizeof(REAL));
  REAL* sm_buf = reinterpret_cast<REAL*>(smem_raw + (size_t)CQ_SLOTS * CQ_ELEMS * sizeof(REAL)
                                         + (size_t)(T - 1) * RING_SLOTS * RING_SLOT * sizeof(REAL));
  __shared__ uint64_t mbar[POOL];
  __shared__ uint32_t s_tmem_base;

  if (threadIdx.x == 0 && threadIdx.y == 0)
    for (int i = 0; i < POOL; ++i) mbar_init(&mbar[i]);
  if constexpr (KN::CQ_POISON) {
    for (int i = (int)(threadIdx.y * LANES + threadIdx.x); i < CQ_SLOTS * CQ_ELEMS;
         i += LANES * NWARP)
      sm_cq[i] = (REAL)1e30;
  }
  if constexpr (BUFK == BUF_TMEM) {
    __syncwarp();
    if (_w == 0) {
      tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tmem_base), (uint32_t)TM_ALLOC);
      tm_relinquish();
    }
  }
  __syncthreads();
  const uint32_t tm_base  = (BUFK == BUF_TMEM) ? s_tmem_base : 0u;
  const uint32_t tm_qbase = (uint32_t)(_w & 3) * 32u;
  const uint32_t tm_mcol  = (TMEM_MEMBERS == 1) ? 0u : (uint32_t)((_w >> 2) * BT::NCOLS);
  const uint32_t tm_cbase = tm_addr(tm_base, tm_qbase, tm_mcol);

  Pay rbuf[(BUFK == BUF_REG) ? T * NPAY : 1];

  constexpr int PARK_SEG   = BT::PARK_SEG;
  constexpr int PARK_ELEMS = NWARP * PARK_SEG;
  auto sm_park_idx = [&](int tier, int i) -> int {
    const int seg = (KN::PARK_ALIAS ? 0 : _w) * PARK_SEG;
    return seg + (tier * NPAY + i) * LANES + _lane;
  };
  static_assert(BUFK != BUF_SMEM || PARK_SEG == T * NPAY * LANES, "park segment law");
  static_assert(BUFK != BUF_SMEM ||
                (NWARP - 1) * PARK_SEG + (T - 1) * NPAY * LANES + (NPAY - 1) * LANES + (LANES - 1)
                  < PARK_ELEMS,
                "SMEM park index escapes the reserved region (would silently corrupt the mbarrier "
                "pool / the ring): the index law and Cfg::smem_bytes() have drifted apart");
  static_assert(!KN::PARK_ALIAS || BUFK == BUF_SMEM,
                "PARK_ALIAS is the SMEM park-separation negative control; on REG/TMEM it would be "
                "a NO-OP and the control would report a vacuous PASS.  Build it with -DRECEM_BUF=1.");
  static_assert(!KN::PARK_ALIAS || NWARP >= 2,
                "PARK_ALIAS with a single warp aliases nothing - vacuous control");

  auto buf_park = [&](int tier, Pay* p) {
    if constexpr (BUFK == BUF_TMEM) {
      tm_xfer_off<0, NPAY, true, TMW, TM_COLALIGN>(tm_cbase + (uint32_t)(tier * TIERW), p);
    } else if constexpr (BUFK == BUF_SMEM) {
      #pragma unroll
      for (int i = 0; i < NPAY; ++i) sm_buf[sm_park_idx(tier, i)] = p[i];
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
      for (int i = 0; i < NPAY; ++i) p[i] = sm_buf[sm_park_idx(tier, i)];
    } else {
      #pragma unroll
      for (int i = 0; i < NPAY; ++i) p[i] = rbuf[tier * NPAY + i];
    }
  };
  auto buf_wait_restore = [&]() { if constexpr (BUFK == BUF_TMEM) tm_wait_ld(); };

  #pragma unroll
  for (int m = 0; m < LEAD; ++m)
    tma_load_row<REAL, NBOX, BOXW>(sm_cq, modN<CQ_SLOTS>(m), m, CQ_ELEMS * (int)sizeof(REAL),
                                   mbar, &tmap, bxS, max(0, min(y_start - RAD + m, ny - 1)));
  #pragma unroll
  for (int m = 0; m < RTW; ++m) tma_wait_row(mbar, m);

  {
    Pay z[NPAY];
    #pragma unroll
    for (int i = 0; i < NPAY; ++i) z[i] = Pay(0);
    if constexpr (ROLLT) {
      #pragma unroll 1
      for (int t = 0; t < T; ++t) buf_park(t, z);
    } else {
      unroll_ic(std::make_integer_sequence<int, T>{}, [&](auto t_ic) {
        buf_park(decltype(t_ic)::value, z);
      });
    }
    recem_wait_st_pin<NPAY, BUFK>(z);
  }
  int cur = 0, slot_base = 0;

  auto ystep = [&](int gy, int k_step, bool WARM, bool YG, bool CLAMP) {
    const bool cq_more = (gy + A < y_end);
    if (cq_more) {
      #pragma unroll
      for (int j = 0; j < A; ++j)
        tma_load_row<REAL, NBOX, BOXW>(sm_cq, modN<CQ_SLOTS>(cur + LEAD + j), cur + LEAD + j,
                                       CQ_ELEMS * (int)sizeof(REAL), mbar, &tmap,
                                       bxS, min(gy - RAD + LEAD + j, ny - 1));
    }
    #pragma unroll
    for (int j = 0; j < A; ++j) tma_wait_row(mbar, cur + 2 * RAD + j);

    CT fresh[A][CX];
    Pay lzv[NLZ][NPAY];
    Pay pkv[NPK][NPAY];
    if constexpr (SERFAM) { (void)lzv; (void)pkv; }
    if constexpr (IS_BAT) buf_restore_issue(0, lzv[0]);
    if constexpr (IS_FUL)
      unroll_ic(std::make_integer_sequence<int, T>{},
                [&](auto t_ic) { buf_restore_issue(decltype(t_ic)::value, lzv[decltype(t_ic)::value]); });
    auto carrier_cell = [](const CT* row, int c) -> REAL {
      if constexpr (PACK2) return p2_sel(row[c >> 1], c & 1);
      else                 return row[c];
    };

    auto tier_body = [&](int tier) {
      const int TIER = tier;
      CT acc[RTW][CX];
      REAL* rg = rings + (tier == 0 ? 0 : (tier - 1) * (RING_SLOTS * RING_SLOT));

      if constexpr (SERFAM) {
        if constexpr (STRICT) recem_sched_fence<KN::FENCE_MODE>();
        Pay land[NPAY];
        buf_restore_issue(TIER, land);
        buf_wait_restore();
        if constexpr (STRICT) { recem_sched_fence<KN::FENCE_MODE>(); recem_opaque_block<NPAY, KN::FENCE_MODE>(land); }
        unpack_restore<REAL, RAD, RTX, RTW, Pay, KN::BUF_POISON>(land, acc);
      } else {
        if constexpr (IS_BAT) {
          recem_wait_merged_pin<NPK * NPAY, BUFK>(&pkv[0][0]);
          unpack_restore<REAL, RAD, RTX, RTW, Pay, KN::BUF_POISON>(lzv[0], acc);
          if (TIER + 1 < T) buf_restore_issue(TIER + 1, lzv[0]);
        } else {
          if (TIER == 0) recem_wait_merged_pin<NPK * NPAY, BUFK>(&pkv[0][0]);
          unpack_restore<REAL, RAD, RTX, RTW, Pay, KN::BUF_POISON>(lzv[TIER], acc);
        }
      }

      #pragma unroll
      for (int j = 0; j < A; ++j)
        #pragma unroll
        for (int c = 0; c < CX; ++c) acc[2 * RAD + j][c] = CT(0);

      if (tier != 0) {
        #pragma unroll
        for (int p = 0; p < A; ++p) {
          REAL* rs = rg + (size_t)modN<RING_SLOTS>(slot_base + p) * RING_SLOT;
          #pragma unroll
          for (int k = 0; k < RAD; ++k) {
            if (_lane == k / RTX)      rs[_w * RING_CHUNK + k]       = carrier_cell(fresh[p], k % RTX);
            const int ge = WARP_X - RAD + k;
            if (_lane == ge / RTX)     rs[_w * RING_CHUNK + RAD + k] = carrier_cell(fresh[p], ge % RTX);
          }
        }
        __syncthreads();
      }

      #pragma unroll
      for (int p = 0; p < A; ++p) {
        REAL* rs = rg + (size_t)modN<RING_SLOTS>(slot_base + p) * RING_SLOT;
        const int cq_h = modN<CQ_SLOTS>(cur + 2 * RAD + p);
        REAL ar[RTX];
        #pragma unroll
        for (int c = 0; c < RTX; ++c) {
          if constexpr (PACK2) {
            ar[c] = (tier == 0) ? sm_cq[(size_t)cq_h * CQ_ELEMS + tcol0 + c]
                                : p2_sel(fresh[p][c >> 1], c & 1);
          } else {
            ar[c] = (tier == 0) ? sm_cq[(size_t)cq_h * CQ_ELEMS + tcol0 + c] : fresh[p][c];
          }
        }

        auto west_band = [&](int k) -> REAL {
          if (tier == 0) return sm_cq[(size_t)cq_h * CQ_ELEMS
                                      + min(max(wx0 - RAD + k, 0), TILE_X - 1)];
          if constexpr (KN::RING_POISON) return REAL(0);
          return rs[min(max((_w - 1) * RING_CHUNK + RAD + k, 0), RING_SLOT - 1)];
        };
        auto east_band = [&](int k) -> REAL {
          if (tier == 0) return sm_cq[(size_t)cq_h * CQ_ELEMS
                                      + min(max(wx0 + WARP_X + k, 0), TILE_X - 1)];
          if constexpr (KN::RING_POISON) return REAL(0);
          return rs[min(max((_w + 1) * RING_CHUNK + k, 0), RING_SLOT - 1)];
        };
        REAL xw[RAD], xe[RAD];
        #pragma unroll
        for (int d = 1; d <= RAD; ++d) {
          const int delta = (d + RTX - 1) / RTX;
          const int cwl = RTX * delta - d;
          const int cel = RTX - 1 + d - RTX * delta;
          xw[d - 1] = __shfl_up_sync(0xffffffffu, ar[cwl], delta);
          xe[d - 1] = __shfl_down_sync(0xffffffffu, ar[cel], delta);
          if constexpr (!KN::SEAM_POISON) {
            if (_lane < delta)          xw[d - 1] = west_band(RAD + RTX * _lane - d);
            if (_lane >= LANES - delta) xe[d - 1] = east_band(RTX * _lane + RTX - 1 + d - WARP_X);
          }
        }

        if constexpr (PACK2) {
          auto cellv = [&](int i) -> REAL {
            if (i < 0)     return xw[-i - 1];
            if (i >= RTX)  return xe[i - RTX];
            return ar[i];
          };
          #pragma unroll
          for (int j = 0; j < CX; ++j) {
            P2 e2[2 * RAD + 1];
            #pragma unroll
            for (int dx = -RAD; dx <= RAD; ++dx) {
              const int i = 2 * j + dx;
              e2[dx + RAD] = p2_mk(cellv(i), cellv(i + 1));
            }
            #pragma unroll
            for (int dy = -RAD; dy <= RAD; ++dy) {
              const int m = RAD + p - dy;
              #pragma unroll
              for (int dx = -RAD; dx <= RAD; ++dx)
                p2_fma(acc[m][j], e2[dx + RAD],
                       p2_bcast(coeff.v[(dy + RAD) * (2 * RAD + 1) + (dx + RAD)]));
            }
          }
        } else {
        #pragma unroll
        for (int c = 0; c < RTX; ++c) {
          REAL xt[2 * RAD + 1];
          xt[RAD] = ar[c];
          #pragma unroll
          for (int d = 1; d <= RAD; ++d) {
            xt[RAD - d] = (c - d >= 0)       ? ar[c - d] : xw[d - c - 1];
            xt[RAD + d] = (c + d <= RTX - 1) ? ar[c + d] : xe[c + d - RTX];
          }
          #pragma unroll
          for (int dy = -RAD; dy <= RAD; ++dy) {
            const int m = RAD + p - dy;
            REAL s = acc[m][c];
            #pragma unroll
            for (int dx = -RAD; dx <= RAD; ++dx)
              s = recem_fma(coeff.v[(dy + RAD) * (2 * RAD + 1) + (dx + RAD)], xt[dx + RAD], s);
            acc[m][c] = s;
          }
        }
        }

        {
          bool en_p = true;
          if (tier == T - 1) {
            if (WARM) en_p = en_p && (k_step + p >= RAMP);
            if (YG)   en_p = en_p && (gy + p < y_end);
          }
          const int P = gy - RAD * (T - 1) + p;
          #pragma unroll
          for (int c = 0; c < CX; ++c) {
            if (tier < T - 1) {
              fresh[p][c] = acc[p][c];
            } else if (en_p) {
              if constexpr (PACK2) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                  const int tcol = tcol0 + 2 * c + h;
                  bool wr = (tcol >= RAD * T) && (tcol <= TILE_X - 1 - RAD * T);
                  if (CLAMP) wr = wr && (bxS + tcol < nx - RAD * T);
                  if (wr) arg_out[(long)P * pitch + (bxS + tcol)] = p2_sel(acc[p][c], h);
                }
              } else {
              const int tcol = tcol0 + c;
              bool wr = (tcol >= RAD * T) && (tcol <= TILE_X - 1 - RAD * T);
              if (CLAMP) wr = wr && (bxS + tcol < nx - RAD * T);
              if (wr) arg_out[(long)P * pitch + (bxS + tcol)] = acc[p][c];
              }
            }
          }
        }
      }

      if constexpr (SERFAM) {
        Pay pk[NPAY];
        pack_park<REAL, RAD, RTX, RTW>(acc, pk);
        if constexpr (STRICT) recem_sched_fence<KN::FENCE_MODE>();
        buf_park(TIER, pk);
        recem_wait_st_pin<NPAY, BUFK>(pk);
        if constexpr (STRICT) recem_sched_fence<KN::FENCE_MODE>();
      } else {
        pack_park<REAL, RAD, RTX, RTW>(acc, pkv[IS_FUL ? TIER : 0]);
        buf_park(TIER, pkv[IS_FUL ? TIER : 0]);
      }
    };

    if constexpr (ROLLT) {
      #pragma unroll 1
      for (int tier = 0; tier < T; ++tier) tier_body(tier);
    } else {
      unroll_ic(std::make_integer_sequence<int, T>{},
                [&](auto tier_ic) { tier_body(decltype(tier_ic)::value); });
    }
    if constexpr (!SERFAM) recem_wait_st_pin<NPK * NPAY, BUFK>(&pkv[0][0]);

    slot_base += A; cur += A;
  };

  constexpr int NWARM = (RAMP + A - 1) / A;
  if constexpr (ONE_BODY) {
    #pragma unroll 1
    for (int gy = y_start; gy < y_end; gy += A) ystep(gy, gy - y_start, true, true, true);
  } else if (blk_interior) {
    int gy = y_start;
    #pragma unroll 1
    for (int m = 0; m < NWARM; ++m, gy += A) ystep(gy, gy - y_start, true, false, false);
    for (; gy < y_start + YSEG; gy += A)     ystep(gy, gy - y_start, false, false, false);
    for (; gy < y_end; gy += A)              ystep(gy, gy - y_start, false, true, false);
  } else {
    for (int gy = y_start; gy < y_end; gy += A) ystep(gy, gy - y_start, true, true, true);
  }

  if constexpr (BUFK == BUF_TMEM) {
    tm_wait_st(); tm_wait_ld();
    __syncthreads();
    if (_w == 0) tm_dealloc(tm_base, (uint32_t)TM_ALLOC);
  }
}

#define RECEM_CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
  std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(2);} } while(0)
#define RECEM_DRV(x) do { CUresult _r = (x); if (_r != CUDA_SUCCESS) { const char* s = nullptr; \
  cuGetErrorString(_r, &s); std::fprintf(stderr, "DRV %s:%d: %s\n", __FILE__, __LINE__, s ? s : "?"); std::exit(2);} } while(0)

template <class REAL, int RAD, int T, int RTX, int RTY, int BUFK, int SCHEDK,
          int LEAD, int YSEG, int TMW = 32, int MINCTA = 2, class KN = KnobsDefault>
struct Cfg {
  using BT = BufTraits<REAL, RAD, T, RTX, RTY, BUFK>;
  using Knob = KN;
  static constexpr int NWARP = KN::NWARP, TMEM_MEMBERS = KN::MEMBERS;
  static constexpr int CW = rt<REAL>::cw;
  static constexpr int A = RTY, RTW = 2 * RAD + RTY, PBUF = 2 * RAD, S = RAD;
  static constexpr int WARP_X = LANES * RTX, TILE_X = NWARP * WARP_X;
  static constexpr int SX = (TILE_X - 2 * RAD * T) & ~3;
  static constexpr int CQ_SLOTS = LEAD + A, CQ_ELEMS = TILE_X;
  static constexpr int RING_CHUNK = 2 * RAD, RING_SLOT = NWARP * RING_CHUNK;
  static constexpr int RING_SLOTS = ring_slots(A, T);
  static constexpr int NPAY = BT::NPAY, TM_COLS = BT::NCOLS, TIERW = BT::TIERW;
  static constexpr int TM_ALLOC = pow2ceil(cmax(32, TM_COLS * TMEM_MEMBERS));
  static constexpr int RAMP = (KN::RAMP_STAR ? 2 * RAD * (T - 1) : 2 * RAD * T);
  static constexpr int POOL = YSEG + 2 * RAD * T + LEAD + A + 8;
  static constexpr int BOXW = cmin(TILE_X, 256), NBOX = TILE_X / BOXW;
  static constexpr size_t CQ_B   = (size_t)CQ_SLOTS * CQ_ELEMS * sizeof(REAL);
  static constexpr size_t RING_B = (size_t)(T - 1) * RING_SLOTS * RING_SLOT * sizeof(REAL);
  static constexpr size_t PARK_B = (BUFK == BUF_SMEM)
                                 ? (size_t)NWARP * BT::PARK_SEG * sizeof(REAL) : (size_t)0;
  static constexpr size_t DYN_B  = CQ_B + RING_B + PARK_B;
  static constexpr int PARK_WORDS_PER_LANE = T * NPAY;
  static size_t smem_bytes() { return DYN_B; }
};

struct SmemAcct {
  size_t cq, ring, park, dyn, stat, tot, gran, deficit;
  int cap_block, per_sm, cta_smem, minct_ok;
  const char* binding;
};
template <class REAL, int RAD, int T, int RTX, int RTY, int BUFK, int SCHEDK,
          int LEAD, int YSEG, int TMW, int MINCTA, class KN>
SmemAcct recem_smem_acct(int smem_pad) {
  using C = Cfg<REAL, RAD, T, RTX, RTY, BUFK, SCHEDK, LEAD, YSEG, TMW, MINCTA, KN>;
  auto K = recem_stencil<REAL, RAD, T, RTX, RTY, BUFK, SCHEDK, LEAD, YSEG, TMW, MINCTA, KN>;
  cudaFuncAttributes fa; RECEM_CK(cudaFuncGetAttributes(&fa, K));
  int dev = 0; RECEM_CK(cudaGetDevice(&dev));
  SmemAcct a{};
  RECEM_CK(cudaDeviceGetAttribute(&a.cap_block, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  RECEM_CK(cudaDeviceGetAttribute(&a.per_sm,    cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  a.cq = C::CQ_B; a.ring = C::RING_B; a.park = C::PARK_B;
  a.dyn  = (size_t)((int)C::DYN_B < smem_pad ? smem_pad : (int)C::DYN_B);
  a.stat = (size_t)fa.sharedSizeBytes;
  a.tot  = a.dyn + a.stat;
  a.gran = ((a.tot + 8191) / 8192) * 8192;
  a.deficit = (a.dyn > (size_t)a.cap_block) ? a.dyn - (size_t)a.cap_block : 0;
  a.binding = (a.park >= a.cq && a.park >= a.ring) ? "park"
            : (a.cq   >= a.ring)                   ? "CQ" : "ring";
  a.cta_smem = (int)((size_t)a.per_sm / (a.gran ? a.gran : 1));
  a.minct_ok = ((size_t)MINCTA * a.gran <= (size_t)a.per_sm) ? 1 : 0;
  return a;
}
template <class REAL, int RAD, int T, int RTX, int RTY, int BUFK, int SCHEDK,
          int LEAD, int YSEG, int TMW, int MINCTA, class KN>
SmemAcct recem_smem_gate(int smem_pad, bool verbose) {
  using C = Cfg<REAL, RAD, T, RTX, RTY, BUFK, SCHEDK, LEAD, YSEG, TMW, MINCTA, KN>;
  const SmemAcct a = recem_smem_acct<REAL, RAD, T, RTX, RTY, BUFK, SCHEDK, LEAD, YSEG, TMW,
                                   MINCTA, KN>(smem_pad);
  const int thr = LANES * KN::NWARP;
  if (a.deficit) {
    std::printf("CONFIG ERROR (VOID-S/%s): dynamic smem %zu B EXCEEDS the per-CTA opt-in cap "
                "%d B by %zu B\n", a.binding, a.dyn, a.cap_block, a.deficit);
    std::printf("  account(ONE): CQ=%zu B ((LEAD+A)=%d x W=%d x %zu) + ring=%zu B + park=%zu B "
                "(%s) = dyn %zu B ; binding term = %s\n",
                a.cq, C::CQ_SLOTS, C::TILE_X, sizeof(REAL), a.ring, a.park,
                BUFK == BUF_SMEM ? "threads x T*NPAY words x 4 B" : "0 (carrier is not SMEM)",
                a.dyn, a.binding);
    std::printf("  the cell is VOID-S: NO launch is attempted (exit 3)"
                ".  Fix = drop NWARP / RTX / T, or move the carry to "
                "TMEM/REG, or shrink the CQ residency (CQ_SLOTS = LEAD + A).\n");
    std::fflush(stdout);
    std::exit(3);
  }
  if (verbose) {
    std::printf("smem-account(ONE): CQ=%zu B (%d slots x %d B) + ring=%zu B + park=%zu B "
                "(threads %d x %d words x %zu B) = dyn %zu B + static %zu B = %zu B -> granular "
                "%zu B | cap/CTA=%d B per-SM=%d B (device-queried) -> FITS (headroom %zu B); "
                "binding=%s; CTAs/SM by smem=%d; MINCTA=%d claim %zu B %s\n",
                a.cq, C::CQ_SLOTS, (int)(C::CQ_ELEMS * sizeof(REAL)), a.ring, a.park,
                thr, C::PARK_WORDS_PER_LANE, sizeof(REAL), a.dyn, a.stat, a.tot, a.gran,
                a.cap_block, a.per_sm, (size_t)a.cap_block - a.dyn, a.binding, a.cta_smem,
                MINCTA, (size_t)MINCTA * a.gran,
                a.minct_ok ? "<= per-SM budget: CONSISTENT"
                           : "> per-SM budget: *** VOID-S/OCC - the launch_bounds MINCTA claim "
                             "cannot be met by the smem account; the occupancy number is not "
                             "achievable and must never be quoted ***");
  }
  return a;
}

template <class REAL, int RAD, int T, int RTX, int RTY, int BUFK, int SCHEDK,
          int LEAD, int YSEG, int TMW = 32, int MINCTA = 2, class KN = KnobsDefault>
void recem_launch(const REAL* in, REAL* out, int pitch, int nx, int ny,
                int smem_pad, cudaStream_t stream, const CoeffSet<REAL, RAD>& cf) {
  using C = Cfg<REAL, RAD, T, RTX, RTY, BUFK, SCHEDK, LEAD, YSEG, TMW, MINCTA, KN>;
  auto K = recem_stencil<REAL, RAD, T, RTX, RTY, BUFK, SCHEDK, LEAD, YSEG, TMW, MINCTA, KN>;
  dim3 block(LANES, C::NWARP, 1);
  dim3 grid((nx - 2 * RAD * T + C::SX - 1) / C::SX,
            (ny - 2 * RAD * T + YSEG - 1) / YSEG, 1);
  CUtensorMap tmap;
  RECEM_DRV(recem_tmap<REAL>(&tmap, in, nx, ny, pitch, C::BOXW));
  int real = (int)C::smem_bytes();
  int smem = smem_pad < real ? real : smem_pad;
  (void)recem_smem_gate<REAL, RAD, T, RTX, RTY, BUFK, SCHEDK, LEAD, YSEG, TMW, MINCTA, KN>(
      smem_pad, false);
  RECEM_CK(cudaFuncSetAttribute(K, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  K<<<grid, block, smem, stream>>>(in, out, pitch, nx, ny, tmap, cf);
}

template <class REAL, int RAD, int T, int RTX, int RTY, int BUFK, int SCHEDK,
          int LEAD, int YSEG, int TMW = 32, int MINCTA = 2, class KN = KnobsDefault>
void recem_report(int smem_pad) {
  using C = Cfg<REAL, RAD, T, RTX, RTY, BUFK, SCHEDK, LEAD, YSEG, TMW, MINCTA, KN>;
  auto K = recem_stencil<REAL, RAD, T, RTX, RTY, BUFK, SCHEDK, LEAD, YSEG, TMW, MINCTA, KN>;
  constexpr int NWARP = KN::NWARP, TMEM_MEMBERS = KN::MEMBERS;
  const char* bn[] = { "TMEM", "SMEM", "REG" };
  const char* sn[] = { "V-SER", "V-BAT", "V-SER-STRICT", "V-FUL" };
  int real = (int)C::smem_bytes(); int smem = smem_pad < real ? real : smem_pad;
  const SmemAcct acct =
      recem_smem_gate<REAL, RAD, T, RTX, RTY, BUFK, SCHEDK, LEAD, YSEG, TMW, MINCTA, KN>(smem_pad, true);
  RECEM_CK(cudaFuncSetAttribute(K, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cudaFuncAttributes fa; RECEM_CK(cudaFuncGetAttributes(&fa, K));
  int occ = 0; RECEM_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, K, LANES * NWARP, smem));
  std::printf("config: REAL=%s RAD=%d T=%d RTX=%d RTY(=A)=%d RTW(derived)=%d BUF=%s SCHED=%s "
              "LEAD=%d YSEG=%d TM_SHAPE_NUM=x%d MINCTA=%d FENCE=%d | NWARP=%d TEMPORAL_UNROLL=%d PIPELINE_UNROLL=%d OPFORM=%d\n",
              sizeof(REAL) == 4 ? "f32" : "f64", RAD, T, RTX, RTY, C::RTW, bn[BUFK], sn[SCHEDK],
              LEAD, YSEG, TMW, MINCTA, KN::FENCE_MODE, NWARP, KN::TEMPORAL_UNROLL, KN::PIPELINE_UNROLL, KN::OPFORM);
  if (KN::RAMP_STAR)
    std::printf("*** RAMP_STAR=1 - TEST-ONLY NEGATIVE CONTROL BUILD (star warm ramp 2*R*(T-1)=%d "
                "instead of the box 2*R*T=%d; trap 12), never a measured row ***\n",
                2 * RAD * (T - 1), 2 * RAD * T);
  if (KN::ORIGIN_STAR)
    std::printf("*** ORIGIN_STAR=1 - TEST-ONLY NEGATIVE CONTROL BUILD (star segment origin "
                "by*YSEG+%d instead of the box by*YSEG-%d, box ramp 2*R*T=%d KEPT%s), "
                "never a measured row ***\n",
                RAD, RAD, 2 * RAD * T,
                KN::RAMP_STAR ? "  [+RAMP_STAR: this is the COUPLED literal star fork]" : "");
  if (KN::CQ_POISON)
    std::printf("*** CQ_POISON=1 - TEST-ONLY CONTROL BUILD (whole CQ pre-filled with 1e30; trap 1: "
                "this control must still PASS - a FAIL localises an unwritten-CQ read) ***\n");
  if (KN::RING_POISON) std::printf("*** RING_POISON=1 - TEST-ONLY NEGATIVE CONTROL BUILD, never a measured row ***\n");
  if (KN::SEAM_POISON) std::printf("*** SEAM_POISON=1 - TEST-ONLY NEGATIVE CONTROL BUILD (warp-seam shuffle fixup deleted), never a measured row ***\n");
  if (KN::BUF_POISON)  std::printf("*** BUF_POISON=1 - TEST-ONLY NEGATIVE CONTROL BUILD (restored %s carry replaced by zeros), never a measured row ***\n", bn[BUFK]);
  std::printf("derived: A=%d S=%d P_buf=%d F=RTX=%d cw=%d TM_COLS=%d(x%d members)=%d TM_ALLOC=%d "
              "row_span_W=%d (warp %d x %d) SX=%d threads=%d TMA=%d box%s x %d cols\n",
              C::A, C::S, C::PBUF, RTX, C::CW, C::TM_COLS, TMEM_MEMBERS,
              C::TM_COLS * TMEM_MEMBERS, C::TM_ALLOC, C::TILE_X, NWARP, C::WARP_X, C::SX,
              LANES * NWARP, C::NBOX, C::NBOX == 1 ? "" : "es", C::BOXW);
  std::printf("smem: CQ=%d slots x %d B/row (=%d KB), ring=%d slots x %d B x %d tiers, park=%zu B, "
              "dyn=%d B, static=%zu B\n",
              C::CQ_SLOTS, (int)(C::CQ_ELEMS * sizeof(REAL)),
              (int)((size_t)C::CQ_SLOTS * C::CQ_ELEMS * sizeof(REAL) / 1024),
              C::RING_SLOTS, (int)(C::RING_SLOT * sizeof(REAL)), T - 1,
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

  const int NTAP  = (2 * RAD + 1) * (2 * RAD + 1);
  const int FPC   = 2 * NTAP;
  const int ICELL = NTAP;
  const double rho = (double)C::TILE_X / (double)C::SX;
  std::printf("rad-axis: FPC=%d instr/cell(o%d)=%d shuffles/arriving-row=%d reach=%d lane(s) "
              "coeffs=%d | RING_SLOTS=%d (derived min; retired law0 would ask %d) ring_B=%d | "
              "erosion SX=%d rho_x=%.4f  ramp=%d rows of YSEG=%d (%.2f%%)\n",
              FPC, KN::OPFORM, ICELL, 2 * RAD, (RAD + RTX - 1) / RTX, NTAP,
              C::RING_SLOTS, pow2ceil(cmax(cmax(2 * C::A, C::A + 2), C::RTW)),
              (int)((size_t)(T - 1) * C::RING_SLOTS * C::RING_SLOT * sizeof(REAL)),
              C::SX, rho, C::RAMP, YSEG, 100.0 * C::RAMP / YSEG);
  struct ParamMirror { const REAL* i; REAL* o; int p; int nx; int ny;
                       CUtensorMap tm; CoeffSet<REAL, RAD> c; };
  const unsigned cb_pack = (unsigned)offsetof(ParamMirror, c);
  const unsigned cb_base = 0x380u;
  std::printf("coeff-cbank: cbank_base=0x%x(measured) pack_off=0x%x coeff_off=0x%x words=%d "
              "word_bytes=%d last_off=0x%x (audit law: every word accounted width-weighted, "
              "0 words in GPR/local/global)\n",
              cb_base, cb_pack, cb_base + cb_pack, NTAP, (int)sizeof(REAL),
              cb_base + cb_pack + (unsigned)((NTAP - 1) * (int)sizeof(REAL)));
  if (BUFK == BUF_TMEM) {
    char buf[128]; int o = 0, off = 0, rem = C::NPAY, minw = 32, npieces = 0;
    const int ALIGN = cmin(lowbit(C::TIERW), 32);
    while (rem > 0) {
      const int al = (off == 0) ? ALIGN : cmin(cmin(lowbit(off), ALIGN), 32);
      const int w  = cmin(cmin(p2floor(rem), al), TMW);
      o += std::snprintf(buf + o, sizeof(buf) - o, "%sx%d", npieces ? "+" : "", w);
      minw = cmin(minw, w); off += w; rem -= w; ++npieces;
    }
    std::printf("tm-shape: words/lane/tier=%d(=P_buf*RTX*cw) tier_stride=%d align=%d -> %s "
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
    std::printf("reg-model: acc-window RTX*(2R+RTY)=%d + arriving RTX=%d + fresh A*RTX=%d "
                "+ carry T*2R*RTX*cw=%d = %d words (+ halo/addressing/runway overhead)\n",
                RTX * C::RTW, RTX, C::A * RTX, T * 2 * RAD * RTX * C::CW,
                RTX * C::RTW + RTX + C::A * RTX + T * 2 * RAD * RTX * C::CW);
    if (BUFK == BUF_TMEM) {
      std::printf("tm-members: %d member(s) x %d cols = %d claimed -> alloc %d (pow2ceil of the SUM); "
                  "warp w -> quadrant 32*(w%%4), columns [%d*(w/4), +%d) |",
                  TMEM_MEMBERS, C::TM_COLS, C::TM_COLS * TMEM_MEMBERS, C::TM_ALLOC,
                  C::TM_COLS, C::TM_COLS);
      for (int m = 0; m < TMEM_MEMBERS; ++m)
        std::printf(" m%d=[%d,%d)", m, m * C::TM_COLS, (m + 1) * C::TM_COLS);
      std::printf("  headroom: %d of 512 cols free per resident CTA-set\n",
                  512 - model * C::TM_ALLOC);
    }
  }
  {
    const int nlz = (SCHEDK == SCHED_FUL) ? T : (SCHEDK == SCHED_BAT ? 1 : 0);
    const int npk = nlz;
    const char* seam =
      (SCHEDK == SCHED_BAT) ? "park(tau) POST-compute, un-waited; restore(tau+1) issued after "
                              "tau's zone is consumed; ONE merged wait at phase tau+1 head; visit "
                              "tail drains the last park"
    : (SCHEDK == SCHED_FUL) ? "all T restores issued at the visit head, ONE merged wait at tier 0, "
                              "no fence between tiers, ONE wait::st at the visit tail (compile+gate "
                              "slot only, not measured)"
                            : "restore -> wait -> compute -> park -> wait, per tier (the "
                              "reference; the park drain is exposed)";
    std::printf("lz-account: sched=%s lz_slots=%d pk_slots=%d x NPAY=%d -> pipeline_words=%d "
                "(charged to the schedule, not to the carrier) fences/tier=%s | seam: %s\n",
                sn[SCHEDK], nlz, npk, C::NPAY, (nlz + npk) * C::NPAY,
                (SCHEDK == SCHED_FUL) ? "0 (one per VISIT)" : (SCHEDK == SCHED_BAT ? "1 merged" : "2"),
                seam);
    std::printf("park-seam: POST-compute on EVERY schedule (the carry is INCOMPLETE "
                "partial sums; a pre-compute park drops this visit's contributions - 3dbox measured "
                "7.7e-01 rel error, trap 11.  BAT/FUL move the SYNC, never the park point; the "
                "accumulator poison control is rebuilt on every carrier to keep that honest)\n");
  }
  std::printf("accounts: 1-reg=%d 2-tmem=%d(alloc %d) 3-smem=%d(%zu B) 5-geom=%s -> CTAs/SM=%d, "
              "warps/SM=%d\n",
              regs_a, tmem_a, C::TM_ALLOC, smem_a, totg, (C::SX > 0) ? "OK" : "VOID-G",
              model, model * NWARP);
}

}
