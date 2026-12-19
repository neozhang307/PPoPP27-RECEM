// Temporal-blocking kernel for the 2D star stencil.
// The backend (REG, TMEM or SMEM) and all tuning parameters are compile-time macros.
#pragma once
#include <cuda_runtime.h>
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <utility>
#include <type_traits>

namespace recem {

enum BufKind   { BUF_TMEM = 0, BUF_SMEM = 1, BUF_REG = 2 };
enum SchedKind { SCHED_SER = 0, SCHED_BAT = 1, SCHED_SERX = 2, SCHED_FUL = 3, SCHED_HPF = 4 };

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

static constexpr int LANES = 32;

constexpr int cmax(int a, int b) { return a > b ? a : b; }
constexpr int cmin(int a, int b) { return a < b ? a : b; }
constexpr int pow2ceil(int x) { int p = 1; while (p < x) p <<= 1; return p; }
constexpr int cpopcount(unsigned m) { int c = 0; while (m) { c += (int)(m & 1u); m >>= 1; } return c; }
constexpr int ring_slots(int A, int T) { return pow2ceil(T >= 3 ? A : 2 * A); }
constexpr int p2floor(int x) { int p = 1; while (p * 2 <= x) p *= 2; return p; }

constexpr int TM_MAXSEG = 15;
struct TmPlan {
  int nseg, total, ok;
  int size[TM_MAXSEG];
  int start[TM_MAXSEG];
  constexpr int seg_of(int b) const {
    int s = 0;
    for (int i = 0; i < nseg; ++i) if (b >= start[i]) s = i;
    return s;
  }
  constexpr int col_of(int b, int tierw) const { return (b - start[seg_of(b)]) * tierw; }
};
constexpr TmPlan tm_plan(int nblk, int tierw) {
  TmPlan p{0, 0, 0, {}, {}};
  if (tierw <= 0 || tierw > 256 || nblk <= 0) return p;
  int rem = nblk, placed = 0, prev = 512;
  while (rem > 0) {
    if (p.nseg >= TM_MAXSEG) return p;
    int sz = 0;
    for (int c = 256; c >= 32; c >>= 1)
      if (c <= prev && c / tierw >= 1 && c / tierw <= rem) { sz = c; break; }
    if (sz == 0)
      for (int c = 32; c <= 256; c <<= 1)
        if (c <= prev && c / tierw >= rem) { sz = c; break; }
    if (sz == 0) return p;
    p.size[p.nseg] = sz; p.start[p.nseg] = placed;
    placed += sz / tierw; rem -= sz / tierw; p.total += sz; prev = sz; ++p.nseg;
  }
  p.ok = (p.total <= 480) ? 1 : 0;
  return p;
}
constexpr bool tm_plan_pow2ok(const TmPlan& p) {
  for (int i = 0; i < p.nseg; ++i)
    if (p.size[i] < 32 || p.size[i] > 256 || (p.size[i] & (p.size[i] - 1)) != 0) return false;
  return p.nseg > 0;
}
constexpr bool tm_plan_noninc(const TmPlan& p) {
  for (int i = 1; i < p.nseg; ++i) if (p.size[i] > p.size[i - 1]) return false;
  return true;
}
template <int MEMBERS, int NPARK, int TIERW> struct TmSeg {
  static constexpr TmPlan P = tm_plan(MEMBERS * NPARK, TIERW);
  static constexpr int  NSEG  = P.nseg > 0 ? P.nseg : 1;
  static constexpr int  TOTAL = P.total;
  static constexpr bool OK    = (P.ok != 0);
  static constexpr int size(int i) { return P.size[i]; }
  static constexpr int seg(int b)  { return P.seg_of(b); }
  static constexpr int col(int b)  { return P.col_of(b, TIERW); }
};
template <class REAL>
constexpr int cq_boxw(int tile_x) {
  const int al = 128 / (int)sizeof(REAL);
  return (tile_x >= 256) ? 256 : ((tile_x + al - 1) / al) * al;
}
template <class REAL>
constexpr int cq_nbox(int tile_x) { return (tile_x + cq_boxw<REAL>(tile_x) - 1) / cq_boxw<REAL>(tile_x); }
constexpr int lowbit(int x) { return x & (-x); }

template <int NWARP_, int FENCE_MODE_, int TEMPORAL_UNROLL_, int PIPELINE_UNROLL_, int OPFORM_,
          int RING_POISON_ = 0, int SEAM_POISON_ = 0, int BUF_POISON_ = 0, int PARK_ALIAS_ = 0,
          int WARP_HALO_ = 0, int OVL_WIDEMASK_ = 0, int PARK_TIERS_ = -1,
          int PARK_INTERLEAVE_ = 0>
struct Knobs {
  static constexpr int NWARP      = NWARP_;
  static constexpr int FENCE_MODE = FENCE_MODE_;
  static constexpr int TEMPORAL_UNROLL  = TEMPORAL_UNROLL_;
  static constexpr int PIPELINE_UNROLL    = PIPELINE_UNROLL_;
  static constexpr int OPFORM     = OPFORM_;
  static constexpr int RING_POISON = RING_POISON_;
  static constexpr int SEAM_POISON = SEAM_POISON_;
  static constexpr int BUF_POISON  = BUF_POISON_;
  static constexpr int PARK_ALIAS  = PARK_ALIAS_;
  static constexpr int WARP_HALO   = WARP_HALO_;
  static constexpr int OVL_WIDEMASK = OVL_WIDEMASK_;
  static constexpr int PARK_TIERS  = PARK_TIERS_;
  static constexpr int PARK_INTERLEAVE = PARK_INTERLEAVE_;
  static constexpr int MEMBERS    = (NWARP_ + 3) / 4;
  static_assert(NWARP == 1 || NWARP == 4 || NWARP == 8 || NWARP == 12 || NWARP == 16,
                "RECEM_NWARP: 1 (single-warp CTA, the decoupling lever) or a multiple of 4 "
                "(4 / 8 / 12 / 16) so every TMEM lane quadrant carries the same member count.  "
                "2 and 3 are refused: they would fill the quadrants unequally.");
  static_assert(FENCE_MODE >= 1 && FENCE_MODE <= 4, "RECEM_FENCE_MODE must be 1..4");
  static_assert(OPFORM >= 0 && OPFORM <= 2, "RECEM_OPFORM must be 0 (balanced) / 1 (split) / 2 (chained)");
  static_assert(WARP_HALO == 0 || WARP_HALO == 1, "RECEM_WARP_HALO must be 0 (RING) / 1 (OVERLAP)");
  static_assert(PARK_INTERLEAVE == 0 || PARK_INTERLEAVE == 1,
                "RECEM_PARK_INTERLEAVE must be 0 (park the whole carry) or 1 (park the older RAD "
                "rows, stash the newer RAD rows in registers)");
  static_assert(OVL_WIDEMASK == 0 || WARP_HALO == 1,
                "RECEM_OVL_WIDEMASK is the OVERLAP validity-shrink negative control and is "
                "meaningless (and vacuous) without RECEM_WARP_HALO=1.");
  static_assert(WARP_HALO == 0 || (RING_POISON == 0 && SEAM_POISON == 0),
                "RECEM_WARP_HALO=1 (OVERLAP) with RING_POISON/SEAM_POISON: those negative controls "
                "poison the ring / the seam fixup, neither of which exists under OVERLAP, so the "
                "control would be VACUOUS (identical to the un-poisoned OVERLAP kernel).  The "
                "seam controls are RING-only.");
};
template <int T_>
using KnobsDefaultT = Knobs<4, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, T_>;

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

template <class REAL, int RAD> struct CoeffSet { REAL v[4 * RAD + 1]; };

__device__ __forceinline__ void mbar_init(uint64_t* mbar) {
  unsigned mi = (unsigned)__cvta_generic_to_shared(mbar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mi));
}
__device__ __forceinline__ void tma_wait_row(uint64_t* mbar, int b) {
  unsigned mi = (unsigned)__cvta_generic_to_shared(&mbar[b]);
  asm volatile("{\n.reg .pred p;\nLOOP: mbarrier.try_wait.parity.shared.b64 p, [%0], 0;\n      @!p bra LOOP;\n}" :: "r"(mi));
}
template <class REAL, int NBOX, int BOXW, int S>
__device__ __forceinline__ void tma_load_slab(REAL* sm_base, int slot0, int slot_mod, int mbar_idx,
                                              int row_bytes, uint64_t* mbar, const CUtensorMap* tmap,
                                              int cx, int cy0, int ny) {
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    unsigned slot_stride_bytes = (((unsigned)row_bytes + 127U) / 128U) * 128U;
    unsigned stride_elems = slot_stride_bytes / (unsigned)sizeof(REAL);
    unsigned mi = (unsigned)__cvta_generic_to_shared(&mbar[mbar_idx]);
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;"
                 :: "r"(mi), "r"(S * row_bytes));
    #pragma unroll
    for (int r = 0; r < S; ++r) {
      int slot = slot0 + r; slot -= (slot >= slot_mod) ? slot_mod : 0;
      int cy = cy0 + r; cy = (cy > ny - 1) ? ny - 1 : cy;
      #pragma unroll
      for (int b = 0; b < NBOX; ++b) {
        unsigned si = (unsigned)__cvta_generic_to_shared(sm_base + (unsigned)slot * stride_elems
                                                         + (unsigned)b * BOXW);
        int cxb = cx + b * BOXW;
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                     " [%0], [%1, {%2, %3}], [%4];"
                     :: "r"(si), "l"(tmap), "r"(cxb), "r"(cy), "r"(mi) : "memory");
      }
    }
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(mi));
  }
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
template <int OFF, int N, bool ST, int MAXW, int ALIGN, bool JOINST = false>
__device__ __forceinline__ void tm_xfer_off(uint32_t base_addr, uint32_t* v) {
  if constexpr (N > 0) {
    constexpr int al = (OFF == 0) ? ALIGN : cmin(cmin(lowbit(OFF), ALIGN), 32);
    constexpr int W  = cmin(cmin(p2floor(N), al), MAXW);
    if constexpr (ST) {
      if constexpr (JOINST) asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
      TmOp<W>::st(base_addr + (uint32_t)OFF, v);
      if constexpr (JOINST) asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    } else {
      TmOp<W>::ld(base_addr + (uint32_t)OFF, v);
    }
    tm_xfer_off<OFF + W, N - W, ST, MAXW, ALIGN, JOINST>(base_addr, v + W);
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

template <class REAL, int RAD, int T, int RTX, int RTY, int BUFK, int PARK_TIERS, int ILV = 0>
struct BufTraits {
  static_assert(PARK_TIERS >= 0 && PARK_TIERS <= T,
                "RECEM_PARK_TIERS must be in [0, T]: it is the NUMBER of the deepest tiers whose "
                "carry parks in TMEM.  T = every tier parks (park-all, the default); n in [1,T-1] "
                "parks the deepest n and keeps T-n tiers' carry in a register stash; 0 = no tier "
                "parks (the whole carry is register-stashed and no TMEM claim is taken).");
  static constexpr int NPARK = PARK_TIERS;
  static constexpr int NREGT = T - PARK_TIERS;
  static constexpr int CW    = rt<REAL>::cw;
  static constexpr int PBUF  = 2 * RAD;
  static constexpr int A     = RTY;
  static constexpr int RTW   = 2 * RAD + RTY;
  static constexpr int F     = RTX;
  using Pay = typename std::conditional<BUFK == BUF_TMEM, uint32_t, REAL>::type;
  static constexpr int NPAY  = (BUFK == BUF_TMEM) ? PBUF * F * CW : PBUF * F;
  static constexpr int PARKS = (ILV != 0) ? RAD : PBUF;
  static constexpr int NCOLS = NPARK * PARKS * F * CW;
  static constexpr int TIERW = PARKS * F * CW;
  static constexpr int STASHW = (ILV != 0) ? (PBUF - RAD) * F * CW : 0;
  static constexpr int PARK_SEG = T * NPAY * LANES;
};

template <int ILV, int RAD, int RTX>
__device__ __forceinline__ constexpr int pay_idx(int c, int s) {
  return (ILV != 0) ? (s * RTX + c) : (c * (2 * RAD) + s);
}
template <class REAL, int RAD, int RTX, int RTW, class Pay, int ILV = 0>
__device__ __forceinline__ void pack_park(const REAL (&w)[RTW][RTX], Pay* p) {
  constexpr int PBUF = 2 * RAD, A = RTW - 2 * RAD, CW = rt<REAL>::cw;
  #pragma unroll
  for (int c = 0; c < RTX; ++c)
    #pragma unroll
    for (int s = 0; s < PBUF; ++s) {
      const int idx = pay_idx<ILV, RAD, RTX>(c, s);
      if constexpr (std::is_same<Pay, uint32_t>::value) pack_words(p + idx * CW, w[A + s][c]);
      else                                              p[idx] = w[A + s][c];
    }
}
template <class REAL, int RAD, int RTX, int RTW, class Pay, int POISON = 0, int ILV = 0>
__device__ __forceinline__ void unpack_restore(const Pay* p, REAL (&w)[RTW][RTX]) {
  constexpr int PBUF = 2 * RAD, CW = rt<REAL>::cw;
  if constexpr (POISON) (void)p;
  #pragma unroll
  for (int c = 0; c < RTX; ++c)
    #pragma unroll
    for (int s = 0; s < PBUF; ++s) {
      const int idx = pay_idx<ILV, RAD, RTX>(c, s);
      if constexpr (POISON)                                  w[s][c] = REAL(0);
      else if constexpr (std::is_same<Pay, uint32_t>::value) unpack_words(p + idx * CW, w[s][c]);
      else                                                   w[s][c] = p[idx];
    }
}

template <class REAL, int RAD, int T, int RTX, int RTY, int BUFK, int SCHEDK,
          int LEAD, int YSEG, int TMW, int MINCTA, class KN>
__global__ void __launch_bounds__(LANES* KN::NWARP, MINCTA)
recem_stencil(const REAL* __restrict__ arg_in, REAL* __restrict__ arg_out,
            int pitch, int nx, int ny,
            const __grid_constant__ CUtensorMap tmap,
            const __grid_constant__ CoeffSet<REAL, RAD> coeff) {
  using BT = BufTraits<REAL, RAD, T, RTX, RTY, BUFK, KN::PARK_TIERS, KN::PARK_INTERLEAVE>;
  using Pay = typename BT::Pay;
  constexpr int NWARP        = KN::NWARP;
  constexpr int TMEM_MEMBERS = KN::MEMBERS;
  constexpr int CW    = rt<REAL>::cw;
  constexpr int A     = RTY;
  constexpr int RTW   = 2 * RAD + RTY;
  constexpr int PBUF  = 2 * RAD;
  constexpr int NPAY  = BT::NPAY;
  constexpr int TIERW = BT::TIERW;
  constexpr bool OVL   = (KN::WARP_HALO != 0);
  constexpr int WARP_X = LANES * RTX;
  constexpr int STRIP  = OVL ? (WARP_X - 2 * RAD * T) : WARP_X;
  constexpr int TILE_X = NWARP * STRIP + (OVL ? 2 * RAD * T : 0);
  constexpr int SX = (TILE_X - 2 * RAD * T) & ~3;
  constexpr int CQ_SLOTS = LEAD + A;
  constexpr int BOXW = cq_boxw<REAL>(TILE_X);
  constexpr int NBOX = cq_nbox<REAL>(TILE_X);
  constexpr int CQ_ELEMS = NBOX * BOXW;
  constexpr int RING_CHUNK = 2 * RAD;
  constexpr int RING_SLOT  = OVL ? 0 : NWARP * RING_CHUNK;
  constexpr int RING_SLOTS = OVL ? 1 : ring_slots(A, T);
  constexpr int POOL = YSEG + 2 * RAD * (T - 1) + LEAD + A + 8;
  constexpr int NPARK = BT::NPARK;
  constexpr bool TM_CLAIM = (BUFK == BUF_TMEM && NPARK > 0);
  using TSEG = TmSeg<TMEM_MEMBERS, NPARK, BT::TIERW>;
  constexpr int TM_NSEG  = TSEG::NSEG;
  constexpr int TM_TOTAL = TSEG::TOTAL;
  constexpr int TM_ALLOC = pow2ceil(cmax(32, BT::NCOLS * TMEM_MEMBERS));
  constexpr int TM_COLALIGN = cmin(lowbit(BT::TIERW), 32);
  static_assert(SCHEDK == SCHED_SER || SCHEDK == SCHED_BAT || SCHEDK == SCHED_SERX ||
                SCHEDK == SCHED_FUL || SCHEDK == SCHED_HPF,
                "RECEM_SCHED must be 0 (SER) / 1 (BAT) / 2 (SERX) / 3 (FUL) / 4 (HPF).  An "
                "out-of-range value used to be SILENTLY ALIASED to SER: every schedule test below "
                "is an equality against a named value, so nothing rejected it and the kernel ran "
                "the default while the build line claimed otherwise.");
  constexpr bool IS_BAT   = (SCHEDK == SCHED_BAT);
  constexpr bool IS_FUL   = (SCHEDK == SCHED_FUL);
  constexpr bool STRICT   = (SCHEDK == SCHED_SERX);
  constexpr bool IS_HPF   = (SCHEDK == SCHED_HPF);
  constexpr bool ROLLT    = (KN::TEMPORAL_UNROLL == 0);
  constexpr int ILV    = KN::PARK_INTERLEAVE;
  constexpr int PARKW  = ILV ? BT::TIERW : NPAY;
  constexpr int STASHW = BT::STASHW;
  static_assert(!ILV || PARKW + STASHW == NPAY, "interleave must split the payload exactly");
  constexpr bool ONE_BODY = (KN::PIPELINE_UNROLL == 0);

  static_assert(T >= 2 && T <= 16, "T must be in [2,16]");
  static_assert(TMW >= 8 && TMW <= 32 && (TMW & (TMW - 1)) == 0,
                "RECEM_TM_SHAPE_NUM must be 8/16/32 (multiplicity law: never park narrower than x8)");
  static_assert(MINCTA >= 1 && MINCTA <= 8, "launch_bounds min CTAs/SM out of range");
  static_assert(RTY >= 1, "config error: RTY (= the stream advance A) must be >= 1");
  static_assert(!ROLLT || BUFK != BUF_REG, "RECEM_TEMPORAL_UNROLL with BUF=REG would index the register array\n"
                "    at runtime => forced to local memory (spill).  Rolled tier loop is TMEM/SMEM only.");
  static_assert(WARP_X >= RAD, "x-halo reaches at most one warp: need 32*RTX >= RAD");
  static_assert(SX > 0, "config error: x-tile erosion 2*RAD*T exhausts the CTA row span (VOID-G)");
  static_assert(!OVL || STRIP > 0,
                "RECEM_WARP_HALO=1 (OVERLAP): the 2*RAD*T strip overlap exhausts the warp window "
                "32*RTX - no column would survive per warp (VOID-G).  Raise RTX or lower T.");
  static_assert(CQ_ELEMS % BOXW == 0, "TMA row must split into whole BOXW boxes");
  static_assert((int)(BOXW * sizeof(REAL)) % 16 == 0, "TMA innermost box bytes must be 16B-multiple");
  static_assert(((int)(CQ_ELEMS * sizeof(REAL)) % 128) == 0,
                "CQ slot stride must be a multiple of 128 B: it is the TMA destination stride and "
                "cp.async.bulk.tensor requires 128-B aligned destinations.  A stride that is only "
                "16-B aligned silently writes garbage into every misaligned slot (no fault).");
  static_assert(LEAD >= RTW, "CQ prefetch lead must clear the window span (see LEAD semantics)");
  static_assert(YSEG % A == 0, "YSEG must be a whole number of visits (A rows each)");
  static_assert(YSEG + 2 * RAD * (T - 1) + LEAD + A <= POOL,
                "mbarrier pool too small for the worst-case stream length (see POOL derivation)");
  static_assert(!TM_CLAIM || BT::NCOLS * TMEM_MEMBERS <= 512,
                "TMEM per-lane CAPACITY: M*NCOLS = (NWARP/4)*T*2R*RTX*cw exceeds the 512 columns "
                "of one lane.  Drop RTX, drop NWARP, or segment the "
                "allocation (TM_NSEG).");
  static_assert(!TM_CLAIM || TM_TOTAL <= 480,
                "segmented TMEM claim: the summed claim exceeds the 480-column headroom budget");
  static_assert(!TM_CLAIM || TSEG::OK,
                "segmented TMEM claim: the plan's TOTAL exceeds the 480-column headroom budget, or "
                "the need could not be decomposed into at most 15 power-of-two claims");
  static_assert(!TM_CLAIM || tm_plan_pow2ok(TSEG::P),
                "tcgen05.alloc law: every segment must be a power of two in [32,256]");
  static_assert(!TM_CLAIM || tm_plan_noninc(TSEG::P),
                "tcgen05.alloc law: successive claims must be NON-INCREASING in size");
  static_assert(!ILV || !ROLLT,
                "RECEM_PARK_INTERLEAVE with RECEM_TEMPORAL_UNROLL=0 (rolled tier loop) would index "
                "the per-tier register stash at RUNTIME => forced to local memory (spill).  Use "
                "RECEM_TEMPORAL_UNROLL=1 (the default).");
  static_assert(BUFK != BUF_TMEM || TM_NSEG == 1 || !ROLLT,
                "RECEM_TEMPORAL_UNROLL=0 (rolled tier loop) with a SEGMENTED TMEM claim would index "
                "the per-tier column-origin array at RUNTIME => forced to local memory (spill).  "
                "Use RECEM_TEMPORAL_UNROLL=1, or a geometry whose column need is already a power "
                "of two (which emits a single claim and keeps the runtime-indexable form).");
  static_assert(!TM_CLAIM || TM_NSEG > 1 || TM_ALLOC <= 256,
                "TMEM HEADROOM law: pow2ceil(M*NCOLS) > 256, i.e. the allocation would be 512 "
                "columns = the WHOLE per-lane TMEM (exact fill).  Forbidden by the trap registry "
                "(leave >= one 32-column unit free); never relaxed.  VOID cell: record it.");
  static_assert(!TM_CLAIM || (TM_ALLOC >= 32 && (TM_ALLOC & (TM_ALLOC - 1)) == 0),
                "tcgen05.alloc law: column count must be a power of 2 in [32,512]");
  static_assert(KN::PARK_TIERS == T || BUFK == BUF_TMEM,
                "RECEM_PARK_TIERS counts the deepest tiers that park in TENSOR "
                "MEMORY, so any value other than the park-all default T needs the TMEM carrier: "
                "build with -DRECEM_BUF=0.  This includes PARK_TIERS=0 -- 'no tier parks' is the "
                "register-stash END of the TMEM family's own axis, not the REG carrier, whose "
                "front door stays -DRECEM_BUF=2.");
  static_assert(!TM_CLAIM || BT::NCOLS * TMEM_MEMBERS <= TM_ALLOC,
                "member disjointness: the M member column ranges must fit inside the allocation");
  static_assert(TMEM_MEMBERS == (NWARP == 1 ? 1 : NWARP / 4),
                "member law M = NWARP/4 for a multi-warp CTA; M = 1 for the single-warp CTA "
                "(NWARP=1 uses one quadrant and no warp shares it)");
  static_assert(!IS_FUL || T % 2 == 0, "V-FUL: odd T needs global-phase lz parity (not implemented)");

  const int _lane = (int)threadIdx.x;
  const int _w    = (int)threadIdx.y;
  const int bxS   = blockIdx.x * SX;
  const int wx0   = _w * STRIP;
  const int tcol0 = wx0 + RTX * _lane;
  const int y_start = blockIdx.y * YSEG + RAD;
  const int y_end   = min(y_start + YSEG + 2 * RAD * (T - 1), ny - RAD);
  const bool blk_interior = (bxS + TILE_X - 1 <= nx - 1) &&
                            (y_start + YSEG + 2 * RAD * (T - 1) <= ny - RAD);

  extern __shared__ __align__(128) char smem_raw[];
  REAL* sm_cq = reinterpret_cast<REAL*>(smem_raw);
  REAL* rings = reinterpret_cast<REAL*>(smem_raw + (size_t)CQ_SLOTS * CQ_ELEMS * sizeof(REAL));
  REAL* sm_buf = reinterpret_cast<REAL*>(smem_raw + (size_t)CQ_SLOTS * CQ_ELEMS * sizeof(REAL)
                                         + (size_t)(T - 1) * RING_SLOTS * RING_SLOT * sizeof(REAL));
  __shared__ uint64_t mbar[POOL];
  __shared__ uint32_t s_tmem_base[TM_NSEG];

  if (threadIdx.x == 0 && threadIdx.y == 0)
    for (int i = 0; i < POOL; ++i) mbar_init(&mbar[i]);
  if constexpr (TM_CLAIM) {
    __syncwarp();
    if (_w == 0) {
      unroll_ic(std::make_integer_sequence<int, TM_NSEG>{}, [&](auto s_ic) {
        constexpr int SI = decltype(s_ic)::value;
        tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tmem_base[SI]), (uint32_t)TSEG::size(SI));
      });
      tm_relinquish();
    }
  }
  __syncthreads();
  const uint32_t tm_base  = TM_CLAIM ? s_tmem_base[0] : 0u;
  const uint32_t tm_qbase = (uint32_t)(_w & 3) * 32u;
  constexpr int TM_MSTRIDE = BT::NCOLS;
  const uint32_t tm_mcol  = (TMEM_MEMBERS == 1) ? 0u : (uint32_t)((_w >> 2) * TM_MSTRIDE);
  const uint32_t tm_cbase = tm_addr(tm_base, tm_qbase, tm_mcol);
  uint32_t tm_cb[(TM_CLAIM && TM_NSEG > 1) ? NPARK : 1];
  if constexpr (TM_CLAIM && TM_NSEG > 1) {
    const int _mem = _w >> 2;
    unroll_ic(std::make_integer_sequence<int, TMEM_MEMBERS>{}, [&](auto m_ic) {
      constexpr int MM = decltype(m_ic)::value;
      if (_mem == MM) {
        unroll_ic(std::make_integer_sequence<int, NPARK>{}, [&](auto t_ic) {
          constexpr int TI = decltype(t_ic)::value;
          constexpr int BI = MM * NPARK + TI;
          tm_cb[TI] = tm_addr(s_tmem_base[TSEG::seg(BI)], tm_qbase, (uint32_t)TSEG::col(BI));
        });
      }
    });
  }
  auto tm_tier_base = [&](int tier) -> uint32_t {
    if constexpr (TM_NSEG == 1) return tm_cbase + (uint32_t)((tier - BT::NREGT) * TIERW);
    else                        return tm_cb[tier - BT::NREGT];
  };

  static_assert(KN::PARK_INTERLEAVE == 0 || BUFK == BUF_TMEM,
                "RECEM_PARK_INTERLEAVE parks half the carry in TMEM: build with -DRECEM_BUF=0");
  static_assert(KN::PARK_INTERLEAVE == 0 || KN::PARK_TIERS == T,
                "RECEM_PARK_INTERLEAVE is a full-park experiment: it "
                "is defined against RECEM_PARK_TIERS=T, every tier parking.  A partial park already "
                "keeps whole tiers in registers; interleaving inside one is a different question "
                "and is not implemented.");
  Pay rbuf[(BUFK == BUF_REG) ? T * NPAY
           : ((BUFK == BUF_TMEM && BT::NREGT > 0) ? BT::NREGT * NPAY : 1)];
  Pay ibuf[ILV ? T * STASHW : 1];
  Pay lz[(IS_BAT || IS_HPF) ? NPAY : (IS_FUL ? 2 * NPAY : 1)];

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

  auto buf_park = [&](int tier, const Pay* p) {
    if constexpr (BUFK == BUF_TMEM && BT::NREGT > 0) {
      if (tier < BT::NREGT) {
        #pragma unroll
        for (int i = 0; i < NPAY; ++i) rbuf[tier * NPAY + i] = p[i];
        return;
      }
    }
    if constexpr (TM_CLAIM) {
      if constexpr (ILV) {
        #pragma unroll
        for (int i = 0; i < STASHW; ++i) ibuf[tier * STASHW + i] = p[PARKW + i];
      }
      uint32_t tmp[PARKW];
      #pragma unroll
      for (int i = 0; i < PARKW; ++i) tmp[i] = p[i];
      tm_xfer_off<0, PARKW, true, TMW, TM_COLALIGN, true>(tm_tier_base(tier), tmp);
      asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    } else if constexpr (BUFK == BUF_SMEM) {
      #pragma unroll
      for (int i = 0; i < NPAY; ++i) sm_buf[sm_park_idx(tier, i)] = p[i];
    } else {
      #pragma unroll
      for (int i = 0; i < NPAY; ++i) rbuf[tier * NPAY + i] = p[i];
    }
  };
  auto buf_restore_issue = [&](int tier, Pay* p) {
    if constexpr (BUFK == BUF_TMEM && BT::NREGT > 0) {
      if (tier < BT::NREGT) {
        #pragma unroll
        for (int i = 0; i < NPAY; ++i) p[i] = rbuf[tier * NPAY + i];
        return;
      }
    }
    if constexpr (TM_CLAIM) {
      tm_xfer_off<0, PARKW, false, TMW, TM_COLALIGN>(tm_tier_base(tier), p);
      if constexpr (ILV) {
        #pragma unroll
        for (int i = 0; i < STASHW; ++i) p[PARKW + i] = ibuf[tier * STASHW + i];
      }
    } else if constexpr (BUFK == BUF_SMEM) {
      #pragma unroll
      for (int i = 0; i < NPAY; ++i) p[i] = sm_buf[sm_park_idx(tier, i)];
    } else {
      #pragma unroll
      for (int i = 0; i < NPAY; ++i) p[i] = rbuf[tier * NPAY + i];
    }
  };
  auto buf_wait_park    = [&]() { if constexpr (TM_CLAIM) tm_wait_st(); };
  auto buf_wait_restore = [&]() { if constexpr (TM_CLAIM) tm_wait_ld(); };

  #pragma unroll
  for (int m = 0; m < LEAD; ++m)
    tma_load_row<REAL, NBOX, BOXW>(sm_cq, modN<CQ_SLOTS>(m), m, CQ_ELEMS * (int)sizeof(REAL),
                                   mbar, &tmap, bxS, min(y_start - RAD + m, ny - 1));
  #pragma unroll
  for (int m = 0; m < RTW; ++m) tma_wait_row(mbar, m);

  {
    Pay p[NPAY];
    #pragma unroll
    for (int c = 0; c < RTX; ++c)
      #pragma unroll
      for (int s = 0; s < PBUF; ++s) {
        const REAL v = sm_cq[(size_t)modN<CQ_SLOTS>(s) * CQ_ELEMS + tcol0 + c];
        const int idx = c * PBUF + s;
        if constexpr (std::is_same<Pay, uint32_t>::value) pack_words(p + idx * CW, v);
        else                                              p[idx] = v;
      }
    buf_park(0, p);
    buf_wait_park();
    Pay z[NPAY];
    #pragma unroll
    for (int i = 0; i < NPAY; ++i) z[i] = Pay(0);
    if constexpr (ROLLT) {
      #pragma unroll 1
      for (int t = 1; t < T; ++t) buf_park(t, z);
    } else {
      unroll_ic(std::make_integer_sequence<int, T - 1>{}, [&](auto t_ic) {
        buf_park(decltype(t_ic)::value + 1, z);
      });
    }
    buf_wait_park();
  }
  if constexpr (IS_BAT) buf_restore_issue(0, lz);
  if constexpr (IS_HPF) buf_restore_issue(0, lz);
  if constexpr (IS_FUL) {
    buf_restore_issue(0, lz);
    buf_restore_issue(1, lz + NPAY);
  }

  int cur = 0, slot_base = 0;

  bool wm0[RTX];
  #pragma unroll
  for (int c = 0; c < RTX; ++c) {
    const int lcol0 = RTX * _lane + c;
    const int tcolh = wx0 + lcol0;
    const bool w0 = OVL ? ((lcol0 >= RAD * T) && (lcol0 <= WARP_X - 1 - RAD * T))
                        : ((tcolh >= RAD * T) && (tcolh <= TILE_X - 1 - RAD * T));
    wm0[c] = w0 && (bxS + tcolh < nx - RAD * T);
  }
  REAL* opT = arg_out + (long)(y_start - RAD * (T - 1)) * pitch + (bxS + tcol0);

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

    REAL fresh[A][RTX];

    auto tier_body = [&](int tier) {
      const int TIER = tier;
      const int NEXT = (tier + 1 == T) ? 0 : tier + 1;
      REAL work[RTW][RTX];
      REAL* rg = rings + (tier == 0 ? 0 : (tier - 1) * (RING_SLOTS * RING_SLOT));

      if constexpr (IS_BAT) {
        buf_wait_restore();
        unpack_restore<REAL, RAD, RTX, RTW, Pay, KN::BUF_POISON>(lz, work);
      } else if constexpr (IS_FUL) {
        buf_wait_restore();
        unpack_restore<REAL, RAD, RTX, RTW, Pay, KN::BUF_POISON>(lz + (tier & 1) * NPAY, work);
      } else if constexpr (IS_HPF) {
        buf_wait_restore();
        unpack_restore<REAL, RAD, RTX, RTW, Pay, KN::BUF_POISON>(lz, work);
        buf_restore_issue(NEXT, lz);
      } else {
        if constexpr (STRICT) recem_sched_fence<KN::FENCE_MODE>();
        Pay land[NPAY];
        buf_restore_issue(TIER, land);
        buf_wait_restore();
        if constexpr (STRICT) { recem_sched_fence<KN::FENCE_MODE>(); recem_opaque_block<NPAY, KN::FENCE_MODE>(land); }
        unpack_restore<REAL, RAD, RTX, RTW, Pay, KN::BUF_POISON>(land, work);
      }

      if (tier == 0) {
        #pragma unroll
        for (int j = 0; j < A; ++j)
          #pragma unroll
          for (int c = 0; c < RTX; ++c)
            work[2 * RAD + j][c] = sm_cq[(size_t)modN<CQ_SLOTS>(cur + 2 * RAD + j) * CQ_ELEMS
                                         + tcol0 + c];
        if constexpr (OVL) __syncthreads();
      } else {
        #pragma unroll
        for (int j = 0; j < A; ++j)
          #pragma unroll
          for (int c = 0; c < RTX; ++c) work[2 * RAD + j][c] = fresh[j][c];
      }

      if constexpr (IS_BAT || IS_FUL) {
        Pay pk[NPAY];
        pack_park<REAL, RAD, RTX, RTW>(work, pk);
        buf_park(TIER, pk);
        buf_wait_park();
        if constexpr (IS_BAT) buf_restore_issue(NEXT, lz);
      }

      if constexpr (!OVL) if (tier != 0) {
        #pragma unroll
        for (int p = 0; p < A; ++p) {
          REAL* rs = rg + (size_t)modN<RING_SLOTS>(slot_base + p) * RING_SLOT;
          #pragma unroll
          for (int k = 0; k < RAD; ++k) {
            if (_lane == k / RTX)      rs[_w * RING_CHUNK + k]       = work[RAD + p][k % RTX];
            const int ge = WARP_X - RAD + k;
            if (_lane == ge / RTX)     rs[_w * RING_CHUNK + RAD + k] = work[RAD + p][ge % RTX];
          }
        }
        __syncthreads();
      }

      #pragma unroll
      for (int p = 0; p < A; ++p) {
        const int j = RAD + p;
        bool en_p = true;
        if (tier == T - 1) {
          if (WARM) en_p = en_p && (k_step + p >= 2 * RAD * (T - 1));
          if (YG)   en_p = en_p && (gy + p < y_end);
        }
        if (en_p) {
          const int P = gy - RAD * (T - 1) + p;
          REAL* rs = rg + (size_t)modN<RING_SLOTS>(slot_base + p) * RING_SLOT;
          const int cq_h = modN<CQ_SLOTS>(cur + RAD + p);
          auto west_band = [&](int k) -> REAL {
            if constexpr (OVL) return (void)k, REAL(0);
            else {
            if (tier == 0) return sm_cq[(size_t)cq_h * CQ_ELEMS
                                        + min(max(wx0 - RAD + k, 0), TILE_X - 1)];
            if constexpr (KN::RING_POISON) return REAL(0);
            return rs[min(max((_w - 1) * RING_CHUNK + RAD + k, 0), RING_SLOT - 1)]; }
          };
          auto east_band = [&](int k) -> REAL {
            if constexpr (OVL) return (void)k, REAL(0);
            else {
            if (tier == 0) return sm_cq[(size_t)cq_h * CQ_ELEMS
                                        + min(max(wx0 + WARP_X + k, 0), TILE_X - 1)];
            if constexpr (KN::RING_POISON) return REAL(0);
            return rs[min(max((_w + 1) * RING_CHUNK + k, 0), RING_SLOT - 1)]; }
          };
          REAL xw[RAD], xe[RAD];
          #pragma unroll
          for (int d = 1; d <= RAD; ++d) {
            const int delta = (d + RTX - 1) / RTX;
            const int cwl = RTX * delta - d;
            const int cel = RTX - 1 + d - RTX * delta;
            xw[d - 1] = __shfl_up_sync(0xffffffffu, work[j][cwl], delta);
            xe[d - 1] = __shfl_down_sync(0xffffffffu, work[j][cel], delta);
            if constexpr (!OVL && !KN::SEAM_POISON) {
              if (_lane < delta)          xw[d - 1] = west_band(RAD + RTX * _lane - d);
              if (_lane >= LANES - delta) xe[d - 1] = east_band(RTX * _lane + RTX - 1 + d - WARP_X);
            }
          }
          #pragma unroll
          for (int c = 0; c < RTX; ++c) {
            REAL tW[RAD], tE[RAD], tN[RAD], tS[RAD];
            #pragma unroll
            for (int d = 1; d <= RAD; ++d) {
              tW[d - 1] = (c - d >= 0)       ? work[j][c - d] : xw[d - c - 1];
              tE[d - 1] = (c + d <= RTX - 1) ? work[j][c + d] : xe[c + d - RTX];
              tN[d - 1] = work[j - d][c];
              tS[d - 1] = work[j + d][c];
            }
            REAL acc;
            if constexpr (KN::OPFORM == 2) {
              acc = coeff.v[0] * work[j][c];
              #pragma unroll
              for (int d = 1; d <= RAD; ++d) {
                const int b = 4 * (d - 1) + 1;
                acc = recem_fma(coeff.v[b + 0], tW[d - 1], acc);
                acc = recem_fma(coeff.v[b + 1], tE[d - 1], acc);
                acc = recem_fma(coeff.v[b + 2], tN[d - 1], acc);
                acc = recem_fma(coeff.v[b + 3], tS[d - 1], acc);
              }
            } else if constexpr (KN::OPFORM == 1) {
              REAL p1 = coeff.v[2] * tE[0]; p1 = recem_fma(coeff.v[1], tW[0], p1);
              REAL p2 = coeff.v[4] * tS[0]; p2 = recem_fma(coeff.v[3], tN[0], p2);
              #pragma unroll
              for (int d = 2; d <= RAD; ++d) {
                const int b = 4 * (d - 1) + 1;
                p1 = recem_fma(coeff.v[b + 1], tE[d - 1], p1); p1 = recem_fma(coeff.v[b], tW[d - 1], p1);
                p2 = recem_fma(coeff.v[b + 3], tS[d - 1], p2); p2 = recem_fma(coeff.v[b + 2], tN[d - 1], p2);
              }
              p2 = recem_fma(coeff.v[0], work[j][c], p2);
              acc = p1 + p2;
            } else {
              REAL pWE = coeff.v[2] * tE[0]; pWE = recem_fma(coeff.v[1], tW[0], pWE);
              REAL pNS = coeff.v[4] * tS[0]; pNS = recem_fma(coeff.v[3], tN[0], pNS);
              #pragma unroll
              for (int d = 2; d <= RAD; ++d) {
                const int b = 4 * (d - 1) + 1;
                pWE = recem_fma(coeff.v[b + 1], tE[d - 1], pWE); pWE = recem_fma(coeff.v[b], tW[d - 1], pWE);
                pNS = recem_fma(coeff.v[b + 3], tS[d - 1], pNS); pNS = recem_fma(coeff.v[b + 2], tN[d - 1], pNS);
              }
              REAL pC = coeff.v[0] * work[j][c];
              acc = (pWE + pNS) + pC;
            }

            if (tier < T - 1) {
              fresh[p][c] = acc;
            } else if constexpr (KN::OVL_WIDEMASK != 0) {
              const int tcol = tcol0 + c;
              bool wr = (tcol >= RAD * T) && (tcol <= TILE_X - 1 - RAD * T);
              if (CLAMP) wr = wr && (bxS + tcol < nx - RAD * T);
              if (wr) arg_out[(long)P * pitch + (bxS + tcol)] = acc;
            } else {
              if (wm0[c]) opT[(size_t)p * pitch + c] = acc;
            }
          }
        }
      }

      if (tier == T - 1) opT += (size_t)A * pitch;

      if constexpr (!IS_BAT && !IS_FUL) {
        Pay pk[NPAY];
        pack_park<REAL, RAD, RTX, RTW>(work, pk);
        if constexpr (STRICT) recem_sched_fence<KN::FENCE_MODE>();
        buf_park(TIER, pk);
        buf_wait_park();
        if constexpr (STRICT) recem_sched_fence<KN::FENCE_MODE>();
      }

      if constexpr (IS_FUL) {
        const bool pipe_more = (tier + 2 < T) || (gy + A < y_end);
        if (pipe_more)
          buf_restore_issue((tier + 2 < T) ? tier + 2 : tier + 2 - T, lz + (tier & 1) * NPAY);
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

  constexpr int NWARM = (2 * RAD * (T - 1) + A - 1) / A;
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

  if constexpr (TM_CLAIM) {
    tm_wait_st(); tm_wait_ld();
    __syncthreads();
    if (_w == 0) {
      unroll_ic(std::make_integer_sequence<int, TM_NSEG>{}, [&](auto s_ic) {
        constexpr int SI = TM_NSEG - 1 - decltype(s_ic)::value;
        tm_dealloc(s_tmem_base[SI], (uint32_t)TSEG::size(SI));
      });
    }
  }
}

#define RECEM_CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
  std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(2);} } while(0)
#define RECEM_DRV(x) do { CUresult _r = (x); if (_r != CUDA_SUCCESS) { const char* s = nullptr; \
  cuGetErrorString(_r, &s); std::fprintf(stderr, "DRV %s:%d: %s\n", __FILE__, __LINE__, s ? s : "?"); std::exit(2);} } while(0)

template <class REAL, int RAD, int T, int RTX, int RTY, int BUFK, int SCHEDK,
          int LEAD, int YSEG, int TMW = 32, int MINCTA = 2, class KN = KnobsDefaultT<T>>
struct Cfg {
  using BT = BufTraits<REAL, RAD, T, RTX, RTY, BUFK, KN::PARK_TIERS, KN::PARK_INTERLEAVE>;
  using Knob = KN;
  static constexpr int NWARP = KN::NWARP, TMEM_MEMBERS = KN::MEMBERS;
  static constexpr int CW = rt<REAL>::cw;
  static constexpr int A = RTY, RTW = 2 * RAD + RTY, PBUF = 2 * RAD, S = RAD;
  static constexpr bool OVL = (KN::WARP_HALO != 0);
  static constexpr int WARP_X = LANES * RTX;
  static constexpr int STRIP  = OVL ? (WARP_X - 2 * RAD * T) : WARP_X;
  static constexpr int TILE_X = NWARP * STRIP + (OVL ? 2 * RAD * T : 0);
  static constexpr int SX = (TILE_X - 2 * RAD * T) & ~3;
  static constexpr int CQ_SLOTS = LEAD + A;
  static constexpr int RING_CHUNK = 2 * RAD;
  static constexpr int RING_SLOT  = OVL ? 0 : NWARP * RING_CHUNK;
  static constexpr int RING_SLOTS = OVL ? 1 : ring_slots(A, T);
  static constexpr int NPAY = BT::NPAY, TM_COLS = BT::NCOLS, TIERW = BT::TIERW;
  static constexpr int TM_ALLOC = pow2ceil(cmax(32, TM_COLS * TMEM_MEMBERS));
  static constexpr int NPARK    = BT::NPARK;
  static constexpr bool TM_CLAIM = (BUFK == BUF_TMEM && NPARK > 0);
  using TSEG = TmSeg<TMEM_MEMBERS, NPARK, BT::TIERW>;
  static constexpr int TM_NSEG  = TSEG::NSEG;
  static constexpr int TM_TOTAL = TSEG::TOTAL;
  static constexpr int POOL = YSEG + 2 * RAD * (T - 1) + LEAD + A + 8;
  static constexpr int BOXW = cq_boxw<REAL>(TILE_X);
  static constexpr int NBOX = cq_nbox<REAL>(TILE_X);
  static constexpr int CQ_ELEMS = NBOX * BOXW;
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
  const char* largest;
  const char* voids;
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
  a.deficit = (a.tot > (size_t)a.cap_block) ? a.tot - (size_t)a.cap_block : 0;
  a.largest = (a.park >= a.cq && a.park >= a.ring) ? "park"
            : (a.cq   >= a.ring)                   ? "CQ" : "ring";
  a.voids   = !a.deficit                                    ? ""
            : (a.cq > (size_t)a.cap_block)                  ? "CQ"
            : (a.park && a.tot - a.park <= (size_t)a.cap_block) ? "park" : "sum";
  a.cta_smem = (int)((size_t)a.per_sm / (a.tot ? a.tot : 1));
  a.minct_ok = ((size_t)MINCTA * a.tot <= (size_t)a.per_sm) ? 1 : 0;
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
    std::printf("CONFIG ERROR (VOID-S/%s): static+dynamic smem %zu B (dyn %zu + static %zu) "
                "EXCEEDS the per-CTA opt-in cap %d B by %zu B\n",
                a.voids, a.tot, a.dyn, a.stat, a.cap_block, a.deficit);
    std::printf("  account(ONE): CQ=%zu B ((LEAD+A)=%d x W=%d x %zu) + ring=%zu B + park=%zu B "
                "(%s) = dyn %zu B + static %zu B = tot %zu B ; largest term = %s ; "
                "attributable term = %s%s\n",
                a.cq, C::CQ_SLOTS, C::TILE_X, sizeof(REAL), a.ring, a.park,
                BUFK == BUF_SMEM ? "threads x T*NPAY words x 4 B" : "carrier is not SMEM",
                a.dyn, a.stat, a.tot, a.largest, a.voids,
                std::strcmp(a.voids, "CQ") == 0
                  ? " (CARRIER-INDEPENDENT: this cell is VOID-S on REG and TMEM too)"
                  : (std::strcmp(a.voids, "park") == 0
                       ? " (ATTRIBUTABLE TO THE SMEM CARRIER: removing the park alone clears it)"
                       : " (no single term is responsible - the SUM is)"));
    std::printf("  the cell is VOID-S: NO launch is attempted (exit 3)"
                ".  Fix = drop NWARP / RTX / T, or move the carry to "
                "TMEM/REG, or shrink the CQ residency (CQ_SLOTS = LEAD + A).\n");
    std::fflush(stdout);
    std::exit(3);
  }
  if (verbose) {
    std::printf("smem-account(ONE): CQ=%zu B (%d slots x %d B) + ring=%zu B + park=%zu B "
                "(%s) = dyn %zu B + static %zu B = tot %zu B (granular "
                "%zu B = the 8 KB-rounded MODEL, not the binding quantity) | cap/CTA=%d B "
                "per-SM=%d B (device-queried) -> FITS (headroom %zu B on the TOTAL); "
                "largest=%s; CTAs/SM by smem=%d; MINCTA=%d claim %zu B %s\n",
                a.cq, C::CQ_SLOTS, (int)(C::CQ_ELEMS * sizeof(REAL)), a.ring, a.park,
                BUFK == BUF_SMEM ? "threads x T*NPAY words x 4 B, see park-account below"
                                 : "carrier is not SMEM: the carry is not in shared memory",
                a.dyn, a.stat, a.tot, a.gran,
                a.cap_block, a.per_sm, (size_t)a.cap_block - a.tot, a.largest, a.cta_smem,
                MINCTA, (size_t)MINCTA * a.tot,
                a.minct_ok ? "<= per-SM budget: CONSISTENT"
                           : "> per-SM budget: *** VOID-S/OCC - the launch_bounds MINCTA claim "
                             "cannot be met by the smem account; the occupancy number is not "
                             "achievable and must never be quoted ***");
  }
  return a;
}

template <class REAL, int RAD, int T, int RTX, int RTY, int BUFK, int SCHEDK,
          int LEAD, int YSEG, int TMW = 32, int MINCTA = 2, class KN = KnobsDefaultT<T>>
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
  static int voids_gated_pad = -1;
  if (voids_gated_pad != smem_pad) {
    (void)recem_smem_gate<REAL, RAD, T, RTX, RTY, BUFK, SCHEDK, LEAD, YSEG, TMW, MINCTA, KN>(
        smem_pad, false);
    voids_gated_pad = smem_pad;
  }
  RECEM_CK(cudaFuncSetAttribute(K, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  K<<<grid, block, smem, stream>>>(in, out, pitch, nx, ny, tmap, cf);
}

template <class REAL, int RAD, int T, int RTX, int RTY, int BUFK, int SCHEDK,
          int LEAD, int YSEG, int TMW = 32, int MINCTA = 2, class KN = KnobsDefaultT<T>>
void recem_report(int smem_pad) {
  using C = Cfg<REAL, RAD, T, RTX, RTY, BUFK, SCHEDK, LEAD, YSEG, TMW, MINCTA, KN>;
  auto K = recem_stencil<REAL, RAD, T, RTX, RTY, BUFK, SCHEDK, LEAD, YSEG, TMW, MINCTA, KN>;
  constexpr int NWARP = KN::NWARP, TMEM_MEMBERS = KN::MEMBERS;
  const char* bn[] = { "TMEM", "SMEM", "REG" };
  const char* sn[] = { "V-SER", "V-BAT", "V-SER-STRICT", "V-FUL", "V-HPF" };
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
  if (KN::RING_POISON) std::printf("*** RING_POISON=1 - TEST-ONLY NEGATIVE CONTROL BUILD, never a measured row ***\n");
  if (KN::SEAM_POISON) std::printf("*** SEAM_POISON=1 - TEST-ONLY NEGATIVE CONTROL BUILD (warp-seam shuffle fixup deleted), never a measured row ***\n");
  if (KN::BUF_POISON)  std::printf("*** BUF_POISON=1 - TEST-ONLY NEGATIVE CONTROL BUILD (restored %s carry replaced by zeros), never a measured row ***\n", bn[BUFK]);
  std::printf("derived: A=%d S=%d P_buf=%d F=RTX=%d cw=%d TM_COLS=%d(x%d members)=%d TM_ALLOC=%d "
              "row_span_W=%d (warp %d x %d) WARP_HALO=%s STRIP=%d SX=%d threads=%d "
              "TMA=%d box%s x %d cols (CQ row %d)\n",
              C::A, C::S, C::PBUF, RTX, C::CW, C::TM_COLS, TMEM_MEMBERS,
              C::TM_COLS * TMEM_MEMBERS, C::TM_ALLOC, C::TILE_X, NWARP, C::WARP_X,
              KN::WARP_HALO ? "OVERLAP" : "RING", C::STRIP, C::SX,
              LANES * NWARP, C::NBOX, C::NBOX == 1 ? "" : "es", C::BOXW, C::CQ_ELEMS);
  if (BUFK == BUF_SMEM)
    std::printf("park-account: SMEM segments = NWARP %d x PARK_SEG %d words (= T %d x NPAY %d x "
                "%d lanes) = %zu B total, %d words/lane (== TM_COLS %d: the carrier swap does not "
                "change the per-lane charge) | warp w owns [%d, %d) words: DISJOINT, lane-strided "
                "(bank-clean), no barrier required\n",
                NWARP, C::BT::PARK_SEG, T, C::NPAY, LANES, acct.park, C::PARK_WORDS_PER_LANE,
                C::TM_COLS, 0, C::BT::PARK_SEG);
  const int regs_a = 65536 / (((fa.numRegs + 7) / 8 * 8) * (LANES * NWARP));
  const size_t totg = acct.tot;
  const int smem_a = acct.cta_smem;
  const int tmem_a = !C::TM_CLAIM ? 8 : (480 / C::TM_TOTAL);
  const int model = cmin(cmin(regs_a, smem_a), cmin(tmem_a, 16));
  const bool tmem_binds = C::TM_CLAIM && (tmem_a <= regs_a) && (tmem_a <= smem_a) && (tmem_a < 16);
  char tmb[40]; if (C::TM_CLAIM)      std::snprintf(tmb, sizeof(tmb), "%d(owners)", tmem_a);
                else                  std::snprintf(tmb, sizeof(tmb), "n/a");
  std::printf("occupancy: regs/thread=%d local(spill)=%zu B | accounts CTAs/SM: reg=%d smem=%d "
              "tmem=%s -> MODEL%s%d  (API=%d; API is 1 for any tcgen05 kernel - artifact)%s\n",
              fa.numRegs, (size_t)fa.localSizeBytes, regs_a, smem_a, tmb,
              tmem_binds ? ">=" : "=", model, occ,
              tmem_binds ? "  *** TMEM-BOUND: this is a LOWER BOUND on residency - the tmem term "
                           "counts SIMULTANEOUS OWNERS, and CTAs blocked in tcgen05.alloc are still "
                           "resident.  Measured may exceed it (ncu: model 1, measured "
                           "~2.7 CTAs).  Never quote it as achieved occupancy ***" : "");

  const int FPC   = 8 * RAD + 2;
  const int ICELL = (KN::OPFORM == 2) ? (4 * RAD + 1)
                  : (KN::OPFORM == 1) ? (4 * RAD + 2) : (4 * RAD + 3);
  const double rho = (double)C::TILE_X / (double)C::SX;
  std::printf("rad-axis: FPC=%d instr/cell(o%d)=%d shuffles/row-group=%d reach=%d lane(s) "
              "coeffs=%d | RING_SLOTS=%d (derived min; retired law0 would ask %d) ring_B=%d | "
              "erosion SX=%d rho_x=%.4f  ramp=%d rows of YSEG=%d (%.2f%%)\n",
              FPC, KN::OPFORM, ICELL, 2 * RAD, (RAD + RTX - 1) / RTX, 4 * RAD + 1,
              C::RING_SLOTS, pow2ceil(cmax(cmax(2 * C::A, C::A + 2), C::RTW)),
              (int)((size_t)(T - 1) * C::RING_SLOTS * C::RING_SLOT * sizeof(REAL)),
              C::SX, rho, 2 * RAD * (T - 1), YSEG, 100.0 * 2 * RAD * (T - 1) / YSEG);
  if (C::TM_CLAIM) {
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
    const int m_carry = (BUFK == BUF_REG) ? T * 2 * RAD * RTX * C::CW : 0;
    const int m_lz    = (SCHEDK == SCHED_BAT || SCHEDK == SCHED_HPF) ? C::NPAY : (SCHEDK == SCHED_FUL ? 2 * C::NPAY : 0);
    std::printf("reg-model: window RTX*(2R+RTY)=%d + fresh A*RTX=%d + carry T*2R*RTX*cw=%d "
                "[in registers: %d - charged to the carrier %s] + lz=%d [charged to SCHED %s] "
                "= %d words (+ halo/addressing/runway overhead)\n",
                RTX * C::RTW, C::A * RTX, T * 2 * RAD * RTX * C::CW, m_carry, bn[BUFK],
                m_lz, sn[SCHEDK], RTX * C::RTW + C::A * RTX + m_carry + m_lz);
    if (C::TM_CLAIM) {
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
  std::printf("lz-account: sched=%s lz_words=%d charged-to=SCHED (V-SER 0 | V-BAT NPAY=%d | "
              "V-FUL 2*NPAY=%d) | waits/tier=%s in-flight/tier=%s park-vs-compute=%s\n",
              sn[SCHEDK], (SCHEDK == SCHED_BAT || SCHEDK == SCHED_HPF) ? C::NPAY : (SCHEDK == SCHED_FUL ? 2 * C::NPAY : 0),
              C::NPAY, 2 * C::NPAY,
              SCHEDK == SCHED_BAT ? "1 (merged ld+st, at the NEXT phase head)"
                                  : (SCHEDK == SCHED_FUL ? "1 (ld, architecturally satisfied)"
                                                         : "2 (ld then st, both exposed)"),
              SCHEDK == SCHED_SER || SCHEDK == SCHED_SERX ? "0 (fully exposed)"
                                  : (SCHEDK == SCHED_BAT ? "2 (park + restore, batched)"
                                                         : "1 (restore, distance 2)"),
              SCHEDK == SCHED_BAT || SCHEDK == SCHED_FUL
                ? "PRE-compute (star: the carry is the input plane, compute never writes it)"
                : "POST-compute (ablation floor)");
  char tma2[40];
  if (C::TM_CLAIM)      std::snprintf(tma2, sizeof(tma2), "%d owners(claim %d in %d seg)",
                                      tmem_a, C::TM_TOTAL, C::TM_NSEG);
  else                  std::snprintf(tma2, sizeof(tma2), "n/a(no tcgen05 alloc)");
  std::printf("accounts: 1-reg=%d 2-tmem=%s 3-smem=%d(%zu B, largest %s) 5-geom=%s -> CTAs/SM%s%d, "
              "warps/SM%s%d%s\n",
              regs_a, tma2, smem_a, totg, acct.largest, (C::SX > 0) ? "OK" : "VOID-G",
              tmem_binds ? ">=" : "=", model, tmem_binds ? ">=" : "=", model * NWARP,
              tmem_binds ? "  (LOWER BOUND: tmem term = simultaneous OWNERS; blocked-in-alloc CTAs "
                           "are resident too - see the occupancy line)" : "");
}

}
