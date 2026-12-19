// Temporal-blocking kernel for the 3D star stencil (radius 1 to 4).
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
constexpr int ring_slots(int A, int T) { return pow2ceil(T >= 3 ? A : 2 * A); }
template <int HALO_PACK>
constexpr int ring_rows(int RAD, int RTY) {
  return (HALO_PACK != 0 && RTY <= 2 * RAD) ? RTY : 2 * RAD;
}
constexpr int p2floor(int x) { int p = 1; while (p * 2 <= x) p *= 2; return p; }
constexpr int lowbit(int x) { return x & (-x); }

template <int NWARP_, int FENCE_MODE_, int TEMPORAL_UNROLL_, int PIPELINE_UNROLL_, int OPFORM_>
struct Knobs {
  static constexpr int NWARP      = NWARP_;
  static constexpr int FENCE_MODE = FENCE_MODE_;
  static constexpr int TEMPORAL_UNROLL  = TEMPORAL_UNROLL_;
  static constexpr int PIPELINE_UNROLL = PIPELINE_UNROLL_;
  static constexpr int OPFORM     = OPFORM_;
  static constexpr int HALO_PACK  = 0;
  static constexpr int MEMBERS    = (NWARP_ + 3) / 4;
  static_assert(NWARP == 4 || NWARP == 8 || NWARP == 12 || NWARP == 16,
                "RECEM_NWARP: 4, 8, 12 or 16. "
                "Must be a multiple of 4 so every lane quadrant carries the same member count "
                "(an unbalanced last member would give warps of one quadrant no column block).");
  static_assert(NWARP % 4 == 0, "RECEM_NWARP must be a multiple of 4 (quadrant balance)");
  static_assert(FENCE_MODE >= 1 && FENCE_MODE <= 4, "RECEM_FENCE_MODE must be 1..4");
  static_assert(OPFORM >= 0 && OPFORM <= 2, "RECEM_OPFORM must be 0 (balanced) / 1 (split) / 2 (chained)");
};
template <class KB> struct KnobsRingPack : KB { static constexpr int HALO_PACK = 1; };
using KnobsDefault = Knobs<4, 1, 0, 0, 2>;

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

template <class REAL, int RAD> struct CoeffSet { REAL v[6 * RAD + 1]; };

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

template <class REAL, int RAD, int T, int RTX, int RTY, int RTZ, int BUFK, int SCHEDK,
          int LEAD, int ZSEG, int TMW, int MINCTA, class KN>
__global__ void __launch_bounds__(LANES* KN::NWARP, MINCTA)
recem_stencil(const REAL* __restrict__ arg_in, REAL* __restrict__ arg_out,
            int pitch, int plane, int nx, int ny, int nz,
            const __grid_constant__ CUtensorMap tmap,
            const __grid_constant__ CoeffSet<REAL, RAD> coeff) {
  using BT = BufTraits<REAL, RAD, T, RTX, RTY, RTZ, BUFK>;
  using Pay = typename BT::Pay;
  constexpr int NWARP        = KN::NWARP;
  constexpr int TMEM_MEMBERS = KN::MEMBERS;
  constexpr int CW    = rt<REAL>::cw;
  constexpr int A     = RTZ - 2 * RAD;
  constexpr int PBUF  = 2 * RAD;
  constexpr int NPAY  = BT::NPAY;
  constexpr int TIERW = BT::TIERW;
  constexpr int TILE_X = LANES * RTX, TILE_Y = NWARP * RTY;
  constexpr int SX = (TILE_X - 2 * RAD * T) & ~3;
  constexpr int SY = TILE_Y - 2 * RAD * T;
  constexpr int CQ_SLOTS = LEAD + A;
  constexpr int CQ_ELEMS = TILE_X * TILE_Y;
  constexpr int RING_ROWS  = ring_rows<KN::HALO_PACK>(RAD, RTY);
  constexpr bool RPACK     = (RING_ROWS == RTY) && (RING_ROWS != 2 * RAD);
  constexpr int RING_CHUNK = RING_ROWS * TILE_X;
  constexpr int RING_SLOT  = NWARP * RING_CHUNK;
  constexpr int RING_SLOTS = ring_slots(A, T);
  constexpr int POOL = ZSEG + 2 * RAD * (T - 1) + LEAD + A + 8;
  constexpr int TM_ONESHOT = pow2ceil(cmax(32, BT::NCOLS * TMEM_MEMBERS));
  constexpr int TM_NSEG    = (TM_ONESHOT <= 256) ? 1 : TMEM_MEMBERS;
  constexpr int TM_ALLOC   = (TM_NSEG == 1) ? TM_ONESHOT : pow2ceil(cmax(32, BT::NCOLS));
  constexpr int TM_TOTAL   = TM_NSEG * TM_ALLOC;
  constexpr int TM_COLALIGN = cmin(lowbit(BT::TIERW), 32);
  constexpr bool IS_BAT   = (SCHEDK == SCHED_BAT);
  constexpr bool IS_FUL   = (SCHEDK == SCHED_FUL);
  constexpr bool STRICT   = (SCHEDK == SCHED_SERX);
  constexpr bool ROLLT    = (KN::TEMPORAL_UNROLL == 0);
  constexpr bool ONE_BODY = (KN::PIPELINE_UNROLL == 0);

  static_assert(T >= 2 && T <= 8, "T must be in [2,8]");
  static_assert(TMW >= 8 && TMW <= 32 && (TMW & (TMW - 1)) == 0,
                "RECEM_TM_SHAPE_NUM must be 8/16/32 (multiplicity law: never park narrower than x8)");
  static_assert(MINCTA >= 1 && MINCTA <= 8, "launch_bounds min CTAs/SM out of range");
  static_assert(RTZ >= 2 * RAD + 1, "config error: RTZ <= 2*RAD leaves no computable plane");
  static_assert(!ROLLT || BUFK != BUF_REG, "RECEM_TEMPORAL_UNROLL=0 (rolled tier loop) with BUF=REG would index the register array\n"
                "    at runtime => forced to local memory (spill).  The rolled tier loop is TMEM/SMEM only;\n"
                "    use RECEM_TEMPORAL_UNROLL=1 (the default) with BUF=REG.");
  static_assert(RTY >= RAD, "y-halo reaches at most one warp: need RTY >= RAD");
  static_assert(SX > 0 && SY > 0, "config error: tile erosion 2*RAD*T exhausts the tile (RAD*T too large)");
  static_assert(LEAD >= RTZ, "CQ prefetch lead must clear the window span");
  static_assert(BUFK != BUF_TMEM || TM_ALLOC <= 256,
                "TMEM: a single tcgen05.alloc claim must be <= 256 columns (512 exact-fills the pool)");
  static_assert(BUFK != BUF_TMEM || TM_TOTAL <= 480,
                "TMEM headroom-unit law: TOTAL per-CTA claim <= 480 (one 32-col unit stays free)");
  static_assert(BUFK != BUF_TMEM || BT::NCOLS <= TM_ALLOC, "TMEM segment must hold one member");
  static_assert(BUFK != BUF_TMEM || BT::NCOLS * TMEM_MEMBERS <= 512, "TMEM per-lane capacity");
  static_assert(!IS_FUL || T % 2 == 0, "V-FUL: odd T needs global-phase lz parity (not implemented; campaign cells are even-T)");

  const int _lane = (int)threadIdx.x;
  const int _wy   = (int)threadIdx.y;
  const int bxS = blockIdx.x * SX, byS = blockIdx.y * SY;
  const int gy0 = byS + RTY * _wy;
  const int z_start = blockIdx.z * ZSEG + RAD;
  const int z_end   = min(z_start + ZSEG + 2 * RAD * (T - 1), nz - RAD);
  const bool blk_interior = (bxS + TILE_X - 1 <= nx - 1) && (byS + TILE_Y - 1 <= ny - 1) &&
                            (z_start + ZSEG + 2 * RAD * (T - 1) <= nz - RAD);

  extern __shared__ __align__(128) char smem_raw[];
  REAL* sm_cq = reinterpret_cast<REAL*>(smem_raw);
  REAL* rings = reinterpret_cast<REAL*>(smem_raw + (size_t)CQ_SLOTS * CQ_ELEMS * sizeof(REAL));
  REAL* sm_buf = reinterpret_cast<REAL*>(smem_raw + (size_t)CQ_SLOTS * CQ_ELEMS * sizeof(REAL)
                                         + (size_t)(T - 1) * RING_SLOTS * RING_SLOT * sizeof(REAL));
  __shared__ uint64_t mbar[POOL];
  __shared__ uint32_t s_tmem_base[TM_NSEG];

  if (threadIdx.x == 0 && threadIdx.y == 0)
    for (int i = 0; i < POOL; ++i) mbar_init(&mbar[i]);
  if constexpr (BUFK == BUF_TMEM) {
    if (_wy == 0) {
      #pragma unroll
      for (int s = 0; s < TM_NSEG; ++s)
        tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tmem_base[s]), (uint32_t)TM_ALLOC);
      tm_relinquish();
    }
  }
  __syncthreads();
  const uint32_t tm_base  = (BUFK == BUF_TMEM) ? s_tmem_base[(TM_NSEG == 1) ? 0 : (_wy >> 2)] : 0u;
  const uint32_t tm_qbase = (uint32_t)(_wy & 3) * 32u;
  const uint32_t tm_mcol  = (TMEM_MEMBERS == 1 || TM_NSEG > 1) ? 0u
                                                               : (uint32_t)((_wy >> 2) * BT::NCOLS);
  const uint32_t tm_cbase = tm_addr(tm_base, tm_qbase, tm_mcol);

  Pay rbuf[(BUFK == BUF_REG) ? T * NPAY : 1];
  Pay lz[IS_BAT ? NPAY : (IS_FUL ? 2 * NPAY : 1)];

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

  #pragma unroll
  for (int m = 0; m < LEAD; ++m)
    tma_load_plane<REAL>(sm_cq, modN<CQ_SLOTS>(m), m, CQ_ELEMS * (int)sizeof(REAL), mbar, &tmap,
                         bxS, byS, min(z_start - RAD + m, nz - 1));
  #pragma unroll
  for (int m = 0; m < RTZ; ++m) tma_wait_plane(mbar, m);

  {
    Pay p[NPAY];
    #pragma unroll
    for (int c = 0; c < RTX; ++c)
      #pragma unroll
      for (int q = 0; q < RTY; ++q)
        #pragma unroll
        for (int s = 0; s < PBUF; ++s) {
          const REAL v = sm_cq[(size_t)modN<CQ_SLOTS>(s) * CQ_ELEMS
                               + (size_t)(RTY * _wy + q) * TILE_X + RTX * _lane + c];
          const int idx = (c * RTY + q) * PBUF + s;
          if constexpr (std::is_same<Pay, uint32_t>::value) pack_words(p + idx * CW, v);
          else                                              p[idx] = v;
        }
    buf_park(0, p);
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
  if constexpr (IS_FUL) {
    buf_restore_issue(0, lz);
    buf_restore_issue(1, lz + NPAY);
  }

  int cur = 0, slot_base = 0;

  auto zstep = [&](int gz, int k_step, bool WARM, bool ZG, bool CLAMP) {
    #pragma unroll
    for (int j = 0; j < A; ++j)
      tma_load_plane<REAL>(sm_cq, modN<CQ_SLOTS>(cur + LEAD + j), cur + LEAD + j,
                           CQ_ELEMS * (int)sizeof(REAL), mbar, &tmap,
                           bxS, byS, min(gz - RAD + LEAD + j, nz - 1));
    #pragma unroll
    for (int j = 0; j < A; ++j) tma_wait_plane(mbar, cur + 2 * RAD + j);

    REAL fresh[RTY][A][RTX];

    auto tier_body = [&](int tier) {
      const int TIER = tier;
      const int NEXT = (tier + 1 == T) ? 0 : tier + 1;
      REAL work[RTY][RTZ][RTX];
      REAL* rg = rings + (tier == 0 ? 0 : (tier - 1) * (RING_SLOTS * RING_SLOT));

      if constexpr (IS_BAT) {
        buf_wait_merged();
        unpack_restore<REAL, RAD, RTX, RTY, RTZ>(lz, work);
      } else if constexpr (IS_FUL) {
        buf_wait_restore();
        unpack_restore<REAL, RAD, RTX, RTY, RTZ>(lz + (tier & 1) * NPAY, work);
      } else {
        if constexpr (STRICT) recem_sched_fence<KN::FENCE_MODE>();
        Pay land[NPAY];
        buf_restore_issue(TIER, land);
        buf_wait_restore();
        if constexpr (STRICT) { recem_sched_fence<KN::FENCE_MODE>(); recem_opaque_block<NPAY, KN::FENCE_MODE>(land); }
        unpack_restore<REAL, RAD, RTX, RTY, RTZ>(land, work);
      }

      if (tier == 0) {
        #pragma unroll
        for (int q = 0; q < RTY; ++q)
          #pragma unroll
          for (int j = 0; j < A; ++j)
            #pragma unroll
            for (int c = 0; c < RTX; ++c)
              work[q][2 * RAD + j][c] = sm_cq[(size_t)modN<CQ_SLOTS>(cur + 2 * RAD + j) * CQ_ELEMS
                                              + (size_t)(RTY * _wy + q) * TILE_X + RTX * _lane + c];
      } else {
        #pragma unroll
        for (int q = 0; q < RTY; ++q)
          #pragma unroll
          for (int j = 0; j < A; ++j)
            #pragma unroll
            for (int c = 0; c < RTX; ++c) work[q][2 * RAD + j][c] = fresh[q][j][c];
      }

      if constexpr (IS_BAT) {
        Pay pk[NPAY];
        pack_park<REAL, RAD, RTX, RTY, RTZ>(work, pk);
        buf_park(TIER, pk);
        buf_restore_issue(NEXT, lz);
      }
      if constexpr (IS_FUL) {
        Pay pk[NPAY];
        pack_park<REAL, RAD, RTX, RTY, RTZ>(work, pk);
        buf_park(TIER, pk);
      }

      REAL yhN[RAD][A][RTX], yhS[RAD][A][RTX];
      if (tier == 0) {
        #pragma unroll
        for (int k = 0; k < RAD; ++k)
          #pragma unroll
          for (int p = 0; p < A; ++p) {
            const int rowN = min(max(RTY * _wy - 1 - k, 0), TILE_Y - 1);
            const int rowS = min(max(RTY * _wy + RTY + k, 0), TILE_Y - 1);
            #pragma unroll
            for (int c = 0; c < RTX; ++c) {
              yhN[k][p][c] = sm_cq[(size_t)modN<CQ_SLOTS>(cur + RAD + p) * CQ_ELEMS
                                   + (size_t)rowN * TILE_X + RTX * _lane + c];
              yhS[k][p][c] = sm_cq[(size_t)modN<CQ_SLOTS>(cur + RAD + p) * CQ_ELEMS
                                   + (size_t)rowS * TILE_X + RTX * _lane + c];
            }
          }
      } else {
        #pragma unroll
        for (int p = 0; p < A; ++p) {
          REAL* rs = rg + (size_t)modN<RING_SLOTS>(slot_base + p) * RING_SLOT;
          if constexpr (RPACK) {
            #pragma unroll
            for (int r = 0; r < RTY; ++r)
              #pragma unroll
              for (int c = 0; c < RTX; ++c)
                rs[_wy * RING_CHUNK + r * TILE_X + RTX * _lane + c] = work[r][RAD + p][c];
          } else {
            #pragma unroll
            for (int k = 0; k < RAD; ++k)
              #pragma unroll
              for (int c = 0; c < RTX; ++c) {
                rs[_wy * RING_CHUNK + k * TILE_X + RTX * _lane + c] = work[k][RAD + p][c];
                rs[_wy * RING_CHUNK + (RAD + k) * TILE_X + RTX * _lane + c] = work[RTY - RAD + k][RAD + p][c];
              }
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
          if (ZG)   en_p = en_p && (gz + p < z_end);
        }
        if (en_p) {
          const int P = gz - RAD * (T - 1) + p;
          REAL* rs = rg + (size_t)modN<RING_SLOTS>(slot_base + p) * RING_SLOT;
          #pragma unroll
          for (int q = 0; q < RTY; ++q) {
            REAL xw[RAD], xe[RAD];
            #pragma unroll
            for (int d = 1; d <= RAD; ++d) {
              const int delta = (d + RTX - 1) / RTX;
              const int cwl = RTX * delta - d;
              const int cel = RTX - 1 + d - RTX * delta;
              xw[d - 1] = __shfl_up_sync(0xffffffffu, work[q][j][cwl], delta);
              xe[d - 1] = __shfl_down_sync(0xffffffffu, work[q][j][cel], delta);
            }
            #pragma unroll
            for (int c = 0; c < RTX; ++c) {
              REAL tW[RAD], tE[RAD], tN[RAD], tS[RAD], tD[RAD], tU[RAD];
              #pragma unroll
              for (int d = 1; d <= RAD; ++d) {
                tW[d - 1] = (c - d >= 0)      ? work[q][j][c - d] : xw[d - c - 1];
                tE[d - 1] = (c + d <= RTX - 1) ? work[q][j][c + d] : xe[c + d - RTX];
                tD[d - 1] = work[q][j - d][c];
                tU[d - 1] = work[q][j + d][c];
                if (tier == 0) {
                  tN[d - 1] = (q - d >= 0)       ? work[q - d][j][c] : yhN[d - q - 1][p][c];
                  tS[d - 1] = (q + d <= RTY - 1) ? work[q + d][j][c] : yhS[q + d - RTY][p][c];
                } else if constexpr (RPACK) {
                  tN[d - 1] = (q - d >= 0) ? work[q - d][j][c]
                      : rs[min(max((_wy - 1) * RING_CHUNK + (q + RTY - d) * TILE_X
                                   + RTX * _lane + c, 0), RING_SLOT - 1)];
                  tS[d - 1] = (q + d <= RTY - 1) ? work[q + d][j][c]
                      : rs[min(max((_wy + 1) * RING_CHUNK + (q + d - RTY) * TILE_X
                                   + RTX * _lane + c, 0), RING_SLOT - 1)];
                } else {
                  tN[d - 1] = (q - d >= 0) ? work[q - d][j][c]
                      : rs[min(max((_wy - 1) * RING_CHUNK + (RAD + (RAD - 1 - (d - q - 1))) * TILE_X
                                   + RTX * _lane + c, 0), RING_SLOT - 1)];
                  tS[d - 1] = (q + d <= RTY - 1) ? work[q + d][j][c]
                      : rs[min(max((_wy + 1) * RING_CHUNK + (q + d - RTY) * TILE_X
                                   + RTX * _lane + c, 0), RING_SLOT - 1)];
                }
              }
              REAL acc;
              if constexpr (KN::OPFORM == 2) {
              acc = coeff.v[0] * work[q][j][c];
              #pragma unroll
              for (int d = 1; d <= RAD; ++d) {
                const int b = 6 * (d - 1) + 1;
                acc = recem_fma(coeff.v[b + 0], tW[d - 1], acc);
                acc = recem_fma(coeff.v[b + 1], tE[d - 1], acc);
                acc = recem_fma(coeff.v[b + 2], tN[d - 1], acc);
                acc = recem_fma(coeff.v[b + 3], tS[d - 1], acc);
                acc = recem_fma(coeff.v[b + 4], tD[d - 1], acc);
                acc = recem_fma(coeff.v[b + 5], tU[d - 1], acc);
              }
              } else if constexpr (KN::OPFORM == 1) {
              {
                REAL p1 = coeff.v[2] * tE[0]; p1 = recem_fma(coeff.v[1], tW[0], p1);
                p1 = recem_fma(coeff.v[4], tS[0], p1); p1 = recem_fma(coeff.v[3], tN[0], p1);
                REAL p2 = coeff.v[6] * tU[0]; p2 = recem_fma(coeff.v[5], tD[0], p2);
                #pragma unroll
                for (int d = 2; d <= RAD; ++d) {
                  const int b = 6 * (d - 1) + 1;
                  p1 = recem_fma(coeff.v[b + 1], tE[d - 1], p1); p1 = recem_fma(coeff.v[b], tW[d - 1], p1);
                  p1 = recem_fma(coeff.v[b + 3], tS[d - 1], p1); p1 = recem_fma(coeff.v[b + 2], tN[d - 1], p1);
                  p2 = recem_fma(coeff.v[b + 5], tU[d - 1], p2); p2 = recem_fma(coeff.v[b + 4], tD[d - 1], p2);
                }
                p2 = recem_fma(coeff.v[0], work[q][j][c], p2);
                acc = p1 + p2;
              }
              } else {
              {
                REAL pWE = coeff.v[2] * tE[0]; pWE = recem_fma(coeff.v[1], tW[0], pWE);
                REAL pNS = coeff.v[4] * tS[0]; pNS = recem_fma(coeff.v[3], tN[0], pNS);
                REAL pDU = coeff.v[6] * tU[0]; pDU = recem_fma(coeff.v[5], tD[0], pDU);
                #pragma unroll
                for (int d = 2; d <= RAD; ++d) {
                  const int b = 6 * (d - 1) + 1;
                  pWE = recem_fma(coeff.v[b + 1], tE[d - 1], pWE); pWE = recem_fma(coeff.v[b], tW[d - 1], pWE);
                  pNS = recem_fma(coeff.v[b + 3], tS[d - 1], pNS); pNS = recem_fma(coeff.v[b + 2], tN[d - 1], pNS);
                  pDU = recem_fma(coeff.v[b + 5], tU[d - 1], pDU); pDU = recem_fma(coeff.v[b + 4], tD[d - 1], pDU);
                }
                REAL pC = coeff.v[0] * work[q][j][c];
                acc = (pWE + pNS) + (pDU + pC);
              }
              }

              if (tier < T - 1) {
                fresh[q][p][c] = acc;
              } else {
                const int trow = RTY * _wy + q, tcol = RTX * _lane + c;
                bool wr = (tcol >= RAD * T) && (tcol <= TILE_X - 1 - RAD * T) &&
                          (trow >= RAD * T) && (trow <= TILE_Y - 1 - RAD * T);
                if (CLAMP) wr = wr && (bxS + tcol < nx - RAD * T) && (gy0 + q < ny - RAD * T);
                if (wr) arg_out[(long)P * plane + (long)(gy0 + q) * pitch + (bxS + tcol)] = acc;
              }
            }
          }
        }
      }

      if constexpr (!IS_BAT && !IS_FUL) {
        Pay pk[NPAY];
        pack_park<REAL, RAD, RTX, RTY, RTZ>(work, pk);
        if constexpr (STRICT) recem_sched_fence<KN::FENCE_MODE>();
        buf_park(TIER, pk);
        buf_wait_park();
        if constexpr (STRICT) recem_sched_fence<KN::FENCE_MODE>();
      }

      if constexpr (IS_FUL) {
        const bool pipe_more = (tier + 2 < T) || (gz + A < z_end);
        if (pipe_more) {
          buf_wait_park();
          buf_restore_issue((tier + 2 < T) ? tier + 2 : tier + 2 - T, lz + (tier & 1) * NPAY);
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

  constexpr int NWARM = (2 * RAD * (T - 1) + A - 1) / A;
  if constexpr (ONE_BODY) {
    #pragma unroll 1
    for (int gz = z_start; gz < z_end; gz += A) zstep(gz, gz - z_start, true, true, true);
  } else if (blk_interior) {
    int gz = z_start;
    #pragma unroll 1
    for (int m = 0; m < NWARM; ++m, gz += A) zstep(gz, gz - z_start, true, false, false);
    for (; gz < z_start + ZSEG; gz += A)     zstep(gz, gz - z_start, false, false, false);
    for (; gz < z_end; gz += A)              zstep(gz, gz - z_start, false, true, false);
  } else {
    for (int gz = z_start; gz < z_end; gz += A) zstep(gz, gz - z_start, true, true, true);
  }

  if constexpr (BUFK == BUF_TMEM) {
    tm_wait_st(); tm_wait_ld();
    __syncthreads();
    if (_wy == 0) {
      if constexpr (TM_NSEG == 1) tm_dealloc(tm_base, (uint32_t)TM_ALLOC);
      else {
        #pragma unroll
        for (int s = 0; s < TM_NSEG; ++s) tm_dealloc(s_tmem_base[s], (uint32_t)TM_ALLOC);
      }
    }
  }
}

#define RECEM_CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
  std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(2);} } while(0)
#define RECEM_DRV(x) do { CUresult _r = (x); if (_r != CUDA_SUCCESS) { const char* s = nullptr; \
  cuGetErrorString(_r, &s); std::fprintf(stderr, "DRV %s:%d: %s\n", __FILE__, __LINE__, s ? s : "?"); std::exit(2);} } while(0)

template <class REAL, int RAD, int T, int RTX, int RTY, int RTZ, int BUFK, int SCHEDK,
          int LEAD, int ZSEG, int TMW = 32, int MINCTA = 2, class KN = KnobsDefault>
struct Cfg {
  using BT = BufTraits<REAL, RAD, T, RTX, RTY, RTZ, BUFK>;
  using Knob = KN;
  static constexpr int NWARP = KN::NWARP, TMEM_MEMBERS = KN::MEMBERS;
  static constexpr int CW = rt<REAL>::cw;
  static constexpr int A = RTZ - 2 * RAD, PBUF = 2 * RAD, S = RAD;
  static constexpr int TILE_X = LANES * RTX, TILE_Y = NWARP * RTY;
  static constexpr int SX = (TILE_X - 2 * RAD * T) & ~3, SY = TILE_Y - 2 * RAD * T;
  static constexpr int CQ_SLOTS = LEAD + A, CQ_ELEMS = TILE_X * TILE_Y;
  static constexpr int RING_ROWS = ring_rows<KN::HALO_PACK>(RAD, RTY);
  static constexpr int RING_CHUNK = RING_ROWS * TILE_X, RING_SLOT = NWARP * RING_CHUNK;
  static constexpr int RING_SLOTS = ring_slots(A, T);
  static constexpr int NPAY = BT::NPAY, TM_COLS = BT::NCOLS, TIERW = BT::TIERW;
  static constexpr int TM_ONESHOT = pow2ceil(cmax(32, TM_COLS * TMEM_MEMBERS));
  static constexpr int TM_NSEG    = (TM_ONESHOT <= 256) ? 1 : TMEM_MEMBERS;
  static constexpr int TM_ALLOC   = (TM_NSEG == 1) ? TM_ONESHOT : pow2ceil(cmax(32, TM_COLS));
  static constexpr int TM_TOTAL   = TM_NSEG * TM_ALLOC;
  static constexpr int POOL = ZSEG + 2 * RAD * (T - 1) + LEAD + A + 8;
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

template <class REAL, int RAD, int T, int RTX, int RTY, int RTZ, int BUFK, int SCHEDK,
          int LEAD, int ZSEG, int TMW = 32, int MINCTA = 2, class KN = KnobsDefault>
void recem_launch(const REAL* in, REAL* out, int pitch, int plane, int nx, int ny, int nz,
                int smem_pad, cudaStream_t stream, const CoeffSet<REAL, RAD>& cf) {
  using C = Cfg<REAL, RAD, T, RTX, RTY, RTZ, BUFK, SCHEDK, LEAD, ZSEG, TMW, MINCTA, KN>;
  auto K = recem_stencil<REAL, RAD, T, RTX, RTY, RTZ, BUFK, SCHEDK, LEAD, ZSEG, TMW, MINCTA, KN>;
  dim3 block(LANES, C::NWARP, 1);
  dim3 grid((nx - 2 * RAD * T + C::SX - 1) / C::SX,
            (ny - 2 * RAD * T + C::SY - 1) / C::SY,
            (nz - 2 * RAD * T + ZSEG - 1) / ZSEG);
  CUtensorMap tmap;
  RECEM_DRV(recem_tmap<REAL>(&tmap, in, nx, ny, nz, pitch, plane, C::TILE_X, C::TILE_Y));
  int real = (int)C::smem_bytes();
  int smem = smem_pad < real ? real : smem_pad;
  RECEM_CK(cudaFuncSetAttribute(K, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  K<<<grid, block, smem, stream>>>(in, out, pitch, plane, nx, ny, nz, tmap, cf);
}

template <class REAL, int RAD, int T, int RTX, int RTY, int RTZ, int BUFK, int SCHEDK,
          int LEAD, int ZSEG, int TMW = 32, int MINCTA = 2, class KN = KnobsDefault>
void recem_report(int smem_pad) {
  using C = Cfg<REAL, RAD, T, RTX, RTY, RTZ, BUFK, SCHEDK, LEAD, ZSEG, TMW, MINCTA, KN>;
  auto K = recem_stencil<REAL, RAD, T, RTX, RTY, RTZ, BUFK, SCHEDK, LEAD, ZSEG, TMW, MINCTA, KN>;
  constexpr int NWARP = KN::NWARP, TMEM_MEMBERS = KN::MEMBERS;
  const char* bn[] = { "TMEM", "SMEM", "REG" };
  const char* sn[] = { "V-SER", "V-BAT", "V-SER-STRICT", "V-FUL" };
  int real = (int)C::smem_bytes(); int smem = smem_pad < real ? real : smem_pad;
  cudaFuncAttributes fa; RECEM_CK(cudaFuncGetAttributes(&fa, K));
  std::printf("config: REAL=%s RAD=%d T=%d RT=%dx%dx%d BUF=%s SCHED=%s LEAD=%d ZSEG=%d "
              "TM_SHAPE_NUM=x%d MINCTA=%d FENCE=%d | NWARP=%d TEMPORAL_UNROLL=%d PIPELINE_UNROLL=%d OPFORM=%d\n",
              sizeof(REAL) == 4 ? "f32" : "f64", RAD, T, RTX, RTY, RTZ, bn[BUFK], sn[SCHEDK], LEAD, ZSEG,
              TMW, MINCTA, KN::FENCE_MODE, NWARP, KN::TEMPORAL_UNROLL, KN::PIPELINE_UNROLL, KN::OPFORM);
  std::printf("derived: A=%d S=%d P_buf=%d F=%d cw=%d TM_COLS=%d(x%d members)=%d TM_ALLOC=%d "
              "TM_NSEG=%d TM_TOTAL=%d tile=%dx%d SX=%d SY=%d threads=%d\n",
              C::A, C::S, C::PBUF, RTX * RTY, C::CW, C::TM_COLS, TMEM_MEMBERS,
              C::TM_COLS * TMEM_MEMBERS, C::TM_ALLOC, C::TM_NSEG, C::TM_TOTAL,
              C::TILE_X, C::TILE_Y, C::SX, C::SY, LANES * NWARP);
  std::printf("smem: CQ=%d slots x %d B, ring=%d slots x %d B x %d, park=%zu B, dyn=%d B, static=%zu B\n",
              C::CQ_SLOTS, (int)(C::CQ_ELEMS * sizeof(REAL)), C::RING_SLOTS,
              (int)(C::RING_SLOT * sizeof(REAL)), T - 1,
              (size_t)(BUFK == BUF_SMEM ? NWARP * T * C::NPAY * LANES * sizeof(REAL) : 0), smem,
              (size_t)fa.sharedSizeBytes);
  {
    int cap = 0, dev = 0; cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&cap, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    const long cqB   = (long)C::CQ_SLOTS * C::CQ_ELEMS * sizeof(REAL);
    const long ringB = (long)(T - 1) * C::RING_SLOTS * C::RING_SLOT * sizeof(REAL);
    const long parkB = (long)(BUFK == BUF_SMEM ? NWARP * T * C::NPAY * LANES * sizeof(REAL) : 0);
    std::printf("smem-bill: CQ(LEAD=%d+A=%d=%d slots) %ld B + ring(derived %d slots x %d rows/warp) "
                "%ld B + park %ld B = %ld B | dyn requested %d B vs sharedMemPerBlockOptin %d B -> "
                "%s by %ld B\n",
                LEAD, C::A, C::CQ_SLOTS, cqB, C::RING_SLOTS, C::RING_ROWS, ringB, parkB,
                cqB + ringB + parkB, smem, cap,
                smem <= cap ? "FITS, headroom" : "*** VOID-S: OVER ***",
                smem <= cap ? (long)(cap - smem) : (long)(smem - cap));
  }
  RECEM_CK(cudaFuncSetAttribute(K, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  int occ = 0; RECEM_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, K, LANES * NWARP, smem));
  const int regs_a = 65536 / (((fa.numRegs + 7) / 8 * 8) * (LANES * NWARP));
  const size_t tot = (size_t)smem + (size_t)fa.sharedSizeBytes;
  const size_t totg = ((tot + 8191) / 8192) * 8192;
  const int smem_a = (int)(233472 / (totg ? totg : 1));
  const int tmem_a = (BUFK != BUF_TMEM) ? 8 : (480 / C::TM_TOTAL);
  const int model = cmin(cmin(regs_a, smem_a), cmin(tmem_a, 16));
  std::printf("occupancy: regs/thread=%d local(spill)=%zu B | accounts CTAs/SM: reg=%d smem=%d "
              "tmem=%d -> MODEL=%d  (API=%d; API is 1 for any tcgen05 kernel - artifact)\n",
              fa.numRegs, (size_t)fa.localSizeBytes, regs_a, smem_a, tmem_a, model, occ);

  const int FPC   = 12 * RAD + 2;
  const int ICELL = (KN::OPFORM == 2) ? (6 * RAD + 1)
                  : (KN::OPFORM == 1) ? (6 * RAD + 2) : (6 * RAD + 3);
  const double rho = (double)(C::TILE_X * C::TILE_Y) / (double)(C::SX * C::SY);
  std::printf("rad-axis: FPC=%d instr/cell(o%d)=%d shuffles/(q,p)-group=%d reach=%d lane(s) "
              "coeffs=%d | RING_SLOTS=%d (derived min; retired law0 would ask %d) HALO_PACK=%d "
              "RING_ROWS=%d/%d ring_B=%d | erosion SX=%d SY=%d rho=%.4f\n",
              FPC, KN::OPFORM, ICELL, 2 * RAD, (RAD + RTX - 1) / RTX, 6 * RAD + 1,
              C::RING_SLOTS, pow2ceil(cmax(cmax(2 * C::A, C::A + 2), RTZ)),
              KN::HALO_PACK, C::RING_ROWS, 2 * RAD,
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
      std::printf("tm-members: %d member(s) x %d cols = %d claimed -> %s: %d x alloc %d = %d total; "
                  "warp w -> quadrant 32*(w%%4) |",
                  TMEM_MEMBERS, C::TM_COLS, C::TM_COLS * TMEM_MEMBERS,
                  C::TM_NSEG == 1 ? "ONE claim (pow2ceil of the SUM)"
                                  : "SEGMENTED (one equal pow2 claim per member)",
                  C::TM_NSEG, C::TM_ALLOC, C::TM_TOTAL);
      for (int m = 0; m < TMEM_MEMBERS; ++m)
        if (C::TM_NSEG == 1) std::printf(" m%d=seg0[%d,%d)", m, m * C::TM_COLS, (m + 1) * C::TM_COLS);
        else                 std::printf(" m%d=seg%d[0,%d)", m, m, C::TM_COLS);
      std::printf("  headroom: %d of 512 cols free per resident CTA-set%s\n",
                  512 - model * C::TM_TOTAL,
                  (512 - model * C::TM_TOTAL) >= 32 ? "" : " *** HEADROOM-UNIT VIOLATION ***");
    }
  }
  std::printf("lz-account: sched=%s lz_words=%d (V-SER 0 | V-BAT %d | V-FUL 2*NPAY=%d)\n",
              sn[SCHEDK], SCHEDK == 1 ? C::NPAY : (SCHEDK == 3 ? 2 * C::NPAY : 0),
              C::NPAY, 2 * C::NPAY);
  std::printf("accounts: 1-reg=%d 2-tmem=%d(alloc %d) 3-smem=%d(%zu B) 5-geom=%s -> CTAs/SM=%d, "
              "warps/SM=%d\n",
              regs_a, tmem_a, C::TM_TOTAL, smem_a, totg,
              (C::SX > 0 && C::SY > 0) ? "OK" : "VOID-G", model, model * NWARP);
}

}
