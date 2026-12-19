// Semantics and latency of tcgen05.shift (cta_group::1, down).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include "../../common/shape_ops.cuh"

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(2);} } while(0)

static const uint32_t NCOLS = 512;

__device__ __forceinline__ void shift_down(uint32_t taddr){
  asm volatile("tcgen05.shift.cta_group::1.down [%0];" :: "r"(taddr) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt){
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar),"r"(cnt):"memory"); }
__device__ __forceinline__ void sh_commit(uint32_t bar){
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :: "r"(bar):"memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t phase){
  uint32_t done=0;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2;"
                 " selp.u32 %0,1,0,p; }" : "=r"(done) : "r"(bar),"r"(phase) : "memory");
  } while(!done);
}

__host__ static inline int dec_tag(uint32_t v){ return (v>>24)==0xE5; }
__host__ static inline int dec_row(uint32_t v){ return (v>>9)&0x7F; }
__host__ static inline int dec_col(uint32_t v){ return v&0x1FF; }

__global__ void __launch_bounds__(256,1)
kMap(unsigned* out, int NWG, int NC, int K, int who, int issLane, int issCol) {
  extern __shared__ __align__(1024) uint32_t dyn[];
  __shared__ __align__(16) uint32_t s_tb[4];
  __shared__ __align__(8)  uint64_t s_bar;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q    = warp & 3;
  const int wg   = warp >> 2;
  const uint32_t grow = (uint32_t)(q*32 + lane);
  if (warp==0){ tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS); tm_relinquish(); }
  __syncthreads();
  const uint32_t base = s_tb[0];
  const uint32_t bar  = (uint32_t)__cvta_generic_to_shared(&s_bar);
  if (tid==0) mbar_init(bar, (who==1)?4:1);
  __syncthreads();
  for (int c=0;c<NC;++c){
    uint32_t col = (uint32_t)(wg*NC + c);
    uint32_t val = enc_rc(grow, col);
    st_32x32b_x1(base + (uint32_t)col, &val);
  }
  tm_wait_st();
  __syncthreads();
  uint32_t phase=0;
  for (int s=0;s<K;++s){
    bool iss=false; uint32_t taddr=base;
    if (who==0){ iss = (warp==0 && lane==0); taddr = base + ((uint32_t)issLane<<16) + (uint32_t)issCol; }
    else if (who==1){ iss = (lane==0 && wg==0); taddr = base + ((uint32_t)(q*32)<<16) + (uint32_t)issCol; }
    else { iss = (warp==0 && lane==0); taddr = base + ((uint32_t)issLane<<16) + (uint32_t)issCol; }
    if (iss){ shift_down(taddr); sh_commit(bar); }
    __syncthreads();
    mbar_wait(bar, phase); phase^=1;
    __syncthreads();
  }
  for (int c=0;c<NC;++c){
    uint32_t col = (uint32_t)(wg*NC + c);
    uint32_t r[1]; ld_32x32b_x1(base + col, r); tm_wait_ld();
    out[wg*128*NC + grow*NC + c] = r[0];
  }
  __syncthreads();
  if (warp==0) tm_dealloc(base, NCOLS);
}

__global__ void __launch_bounds__(32,1)
kShiftChain(unsigned long long* out, unsigned* sink, int R) {
  __shared__ __align__(16) uint32_t s_tb[4];
  __shared__ __align__(8)  uint64_t s_bar;
  const int lane = threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_tb[0];
  const uint32_t bar  = (uint32_t)__cvta_generic_to_shared(&s_bar);
  { uint32_t z[1]={0}; for(int c=0;c<(int)NCOLS;++c){ st_32x32b_x1(base+(uint32_t)c,z);} tm_wait_st(); }
  if (lane==0) mbar_init(bar,1);
  __syncwarp();
  uint32_t addr=base, v[1]={0}, phase=0;
  long long t0,t1,t2,t3;
  t0=clock64();
  #pragma unroll 1
  for(int r=0;r<R;++r){ if(lane==0){ shift_down(addr); sh_commit(bar); } mbar_wait(bar,phase); phase^=1;
    ld_32x32b_x1(addr,v); tm_wait_ld(); addr=base+(v[0]&0u); }
  t1=clock64();
  t2=clock64();
  #pragma unroll 1
  for(int r=0;r<3*R;++r){ if(lane==0){ shift_down(addr); sh_commit(bar); } mbar_wait(bar,phase); phase^=1;
    ld_32x32b_x1(addr,v); tm_wait_ld(); addr=base+(v[0]&0u); }
  t3=clock64();
  sink[lane]=addr^v[0];
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if(lane==0){ out[0]=(unsigned long long)(t1-t0); out[1]=(unsigned long long)(t3-t2); out[2]=base; }
}

template<bool FENCE, bool GENDEP>
__global__ void __launch_bounds__(32,1)
kShiftChainV(unsigned long long* out, unsigned* sink, int R){
  __shared__ __align__(16) uint32_t s_tb[4];
  __shared__ __align__(8)  uint64_t s_bar;
  const int lane = threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_tb[0];
  const uint32_t bar  = (uint32_t)__cvta_generic_to_shared(&s_bar);
  { uint32_t z[1]={0}; for(int c=0;c<(int)NCOLS;++c){ st_32x32b_x1(base+(uint32_t)c,z);} tm_wait_st(); }
  if (lane==0) mbar_init(bar,1);
  __syncwarp();
  uint32_t addr=base, v[1]={0}, phase=0;
  long long t0,t1,t2,t3;
  t0=clock64();
  #pragma unroll 1
  for(int r=0;r<R;++r){ if(lane==0){ shift_down(addr); sh_commit(bar); } mbar_wait(bar,phase); phase^=1;
    if(FENCE) tm_fence_after();
    ld_32x32b_x1(addr,v); tm_wait_ld(); addr = GENDEP ? base+v[0] : base+(v[0]&0u); }
  t1=clock64();
  t2=clock64();
  #pragma unroll 1
  for(int r=0;r<3*R;++r){ if(lane==0){ shift_down(addr); sh_commit(bar); } mbar_wait(bar,phase); phase^=1;
    if(FENCE) tm_fence_after();
    ld_32x32b_x1(addr,v); tm_wait_ld(); addr = GENDEP ? base+v[0] : base+(v[0]&0u); }
  t3=clock64();
  sink[lane]=addr^v[0];
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if(lane==0){ out[0]=(unsigned long long)(t1-t0); out[1]=(unsigned long long)(t3-t2); out[2]=base; }
}

__global__ void __launch_bounds__(32,1)
kLdAnchor(unsigned long long* out, unsigned* sink, int R) {
  __shared__ __align__(16) uint32_t s_tb[4];
  const int lane = threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base=s_tb[0];
  { uint32_t z[1]={0}; st_32x32b_x1(base,z); tm_wait_st(); }
  __syncwarp();
  uint32_t addr=base, v[1]={0};
  long long t0,t1,t2,t3;
  t0=clock64();
  #pragma unroll 1
  for(int r=0;r<R;++r){ ld_32x32b_x1(addr,v); addr=base+v[0]; }
  t1=clock64();
  t2=clock64();
  #pragma unroll 1
  for(int r=0;r<3*R;++r){ ld_32x32b_x1(addr,v); addr=base+v[0]; }
  t3=clock64();
  sink[lane]=addr^v[0];
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if(lane==0){ out[0]=(unsigned long long)(t1-t0); out[1]=(unsigned long long)(t3-t2); out[2]=base; }
}

template<int D, int STRIDE>
__global__ void __launch_bounds__(32,1)
kShiftIssue(unsigned long long* out, unsigned* sink, int R) {
  __shared__ __align__(16) uint32_t s_tb[4];
  __shared__ __align__(8)  uint64_t s_bar;
  const int lane = threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_tb[0];
  const uint32_t bar  = (uint32_t)__cvta_generic_to_shared(&s_bar);
  { uint32_t z[1]={0}; for(int c=0;c<(int)NCOLS;++c){ st_32x32b_x1(base+(uint32_t)c,z);} tm_wait_st(); }
  if (lane==0) mbar_init(bar,1);
  __syncwarp();
  uint32_t taddr[D];
  #pragma unroll
  for(int o=0;o<D;++o) taddr[o]=base+(uint32_t)(o*STRIDE);
  uint32_t phase=0;
  long long t0,t1,t2,t3;
  t0=clock64();
  #pragma unroll 1
  for(int r=0;r<R;++r){ if(lane==0){ _Pragma("unroll") for(int o=0;o<D;++o) shift_down(taddr[o]); sh_commit(bar); }
    mbar_wait(bar,phase); phase^=1; }
  t1=clock64();
  t2=clock64();
  #pragma unroll 1
  for(int r=0;r<3*R;++r){ if(lane==0){ _Pragma("unroll") for(int o=0;o<D;++o) shift_down(taddr[o]); sh_commit(bar); }
    mbar_wait(bar,phase); phase^=1; }
  t3=clock64();
  uint32_t vb[1]; ld_32x32b_x1(base,vb); tm_wait_ld();
  sink[lane]=vb[0];
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if(lane==0){ out[0]=(unsigned long long)(t1-t0); out[1]=(unsigned long long)(t3-t2); out[2]=base; }
}

template<int BATCH, int STRIDE>
__global__ void __launch_bounds__(32,1)
kShiftStream(unsigned long long* out, unsigned* sink, int R) {
  __shared__ __align__(16) uint32_t s_tb[4];
  __shared__ __align__(8)  uint64_t s_bar;
  const int lane = threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_tb[0];
  const uint32_t bar  = (uint32_t)__cvta_generic_to_shared(&s_bar);
  { uint32_t z[1]={0}; for(int c=0;c<(int)NCOLS;++c){ st_32x32b_x1(base+(uint32_t)c,z);} tm_wait_st(); }
  if (lane==0) mbar_init(bar,1);
  __syncwarp();
  uint32_t taddr[BATCH];
  #pragma unroll
  for(int o=0;o<BATCH;++o) taddr[o]=base+(uint32_t)(o*STRIDE);
  long long t0,t1,t2,t3;
  t0=clock64();
  #pragma unroll 1
  for(int r=0;r<R;++r){ if(lane==0){ _Pragma("unroll") for(int o=0;o<BATCH;++o) shift_down(taddr[o]); } }
  t1=clock64();
  t2=clock64();
  #pragma unroll 1
  for(int r=0;r<3*R;++r){ if(lane==0){ _Pragma("unroll") for(int o=0;o<BATCH;++o) shift_down(taddr[o]); } }
  t3=clock64();
  if(lane==0){ sh_commit(bar); } mbar_wait(bar,0);
  uint32_t vb[1]; ld_32x32b_x1(base,vb); tm_wait_ld();
  sink[lane]=vb[0];
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if(lane==0){ out[0]=(unsigned long long)(t1-t0); out[1]=(unsigned long long)(t3-t2); out[2]=base; }
}

template<int BATCH, int STRIDE>
__global__ void __launch_bounds__(512,1)
kShiftEnv(unsigned long long* tstamp, unsigned* sink, int R, int nwarp) {
  __shared__ __align__(16) uint32_t s_tb[4];
  __shared__ __align__(8)  uint64_t s_bar;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (warp==0){ tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS); tm_relinquish(); }
  __syncthreads();
  const uint32_t base = s_tb[0];
  const uint32_t bar  = (uint32_t)__cvta_generic_to_shared(&s_bar);
  if (threadIdx.x==0) mbar_init(bar, nwarp);
  const bool active = (warp < nwarp);
  const uint32_t myoff = (uint32_t)(warp * BATCH * STRIDE);
  uint32_t taddr[BATCH];
  #pragma unroll
  for(int o=0;o<BATCH;++o) taddr[o]=base + myoff + (uint32_t)(o*STRIDE);
  __syncthreads();
  long long t0=0,t1=0;
  if (active){
    t0=clock64();
    #pragma unroll 1
    for(int r=0;r<R;++r){ if(lane==0){ _Pragma("unroll") for(int o=0;o<BATCH;++o) shift_down(taddr[o]); } }
    t1=clock64();
    if(lane==0) sh_commit(bar);
  }
  __syncthreads();
  mbar_wait(bar,0);
  if (warp==0){ uint32_t vb[1]; ld_32x32b_x1(base,vb); tm_wait_ld(); sink[lane]=vb[0]; }
  __syncthreads();
  if (warp==0) tm_dealloc(base, NCOLS);
  if (lane==0){ tstamp[warp*2+0]=(unsigned long long)t0; tstamp[warp*2+1]=(unsigned long long)t1; }
}

template<int N, int STRIDE>
__global__ void __launch_bounds__(32,1)
kShiftIssueFF(unsigned long long* out, unsigned* sink, int R) {
  __shared__ __align__(16) uint32_t s_tb[4];
  __shared__ __align__(8)  uint64_t s_bar;
  const int lane = threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_tb[0];
  const uint32_t bar  = (uint32_t)__cvta_generic_to_shared(&s_bar);
  { uint32_t z[1]={0}; for(int c=0;c<(int)NCOLS;++c){ st_32x32b_x1(base+(uint32_t)c,z);} tm_wait_st(); }
  if (lane==0) mbar_init(bar,1);
  __syncwarp();
  uint32_t taddr[N>0?N:1];
  #pragma unroll
  for(int o=0;o<(N>0?N:1);++o) taddr[o]=base+(uint32_t)(o*STRIDE);
  uint32_t phase=0;
  long long acc1=0, acc2=0;
  #pragma unroll 1
  for(int r=0;r<R;++r){
    long long s=clock64();
    if(lane==0){ _Pragma("unroll") for(int o=0;o<N;++o) shift_down(taddr[o]); }
    long long e=clock64();
    acc1 += (e-s);
    if(lane==0){ sh_commit(bar); }
    mbar_wait(bar,phase); phase^=1;
  }
  #pragma unroll 1
  for(int r=0;r<3*R;++r){
    long long s=clock64();
    if(lane==0){ _Pragma("unroll") for(int o=0;o<N;++o) shift_down(taddr[o]); }
    long long e=clock64();
    acc2 += (e-s);
    if(lane==0){ sh_commit(bar); }
    mbar_wait(bar,phase); phase^=1;
  }
  uint32_t vb[1]; ld_32x32b_x1(base,vb); tm_wait_ld();
  sink[lane]=vb[0];
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if(lane==0){ out[0]=(unsigned long long)acc1; out[1]=(unsigned long long)acc2; out[2]=base; }
}

__device__ __forceinline__ uint64_t make_desc(uint32_t smem_addr, uint32_t lbo,
                                              uint32_t sbo, uint32_t swz) {
  uint64_t d = 0;
  d |= (uint64_t)((smem_addr >> 4) & 0x3FFFu);
  d |= (uint64_t)((lbo >> 4) & 0x3FFFu) << 16;
  d |= (uint64_t)((sbo >> 4) & 0x3FFFu) << 32;
  d |= (uint64_t)1u << 46;
  d |= (uint64_t)(swz & 0x7u) << 61;
  return d;
}
__device__ __forceinline__ void cp_4x256b(uint32_t taddr, uint64_t sd){
  asm volatile("tcgen05.cp.cta_group::1.4x256b [%0], %1;" :: "r"(taddr),"l"(sd):"memory"); }
static const uint32_t CP_LBO = 16, CP_SBO = 256;

template<int N>
__global__ void __launch_bounds__(32,1)
kCpIssueFF(unsigned long long* out, unsigned* sink, int R) {
  __shared__ __align__(1024) uint32_t smem[2048];
  __shared__ __align__(16) uint32_t s_tb[4];
  __shared__ __align__(8)  uint64_t s_bar;
  const int lane = threadIdx.x & 31;
  for (int i=lane;i<2048;i+=32) smem[i]=0u;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_tb[0];
  const uint32_t bar  = (uint32_t)__cvta_generic_to_shared(&s_bar);
  const uint32_t sa   = (uint32_t)__cvta_generic_to_shared(&smem[0]);
  const uint64_t sd   = make_desc(sa, CP_LBO, CP_SBO, 0);
  if (lane==0) mbar_init(bar,1);
  __syncwarp();
  uint32_t taddr[N>0?N:1];
  #pragma unroll
  for(int o=0;o<(N>0?N:1);++o) taddr[o]=base+(uint32_t)(o*8);
  uint32_t phase=0;
  long long acc1=0, acc2=0;
  #pragma unroll 1
  for(int r=0;r<R;++r){
    long long s=clock64();
    if(lane==0){ _Pragma("unroll") for(int o=0;o<N;++o) cp_4x256b(taddr[o],sd); }
    long long e=clock64();
    acc1 += (e-s);
    if(lane==0){ sh_commit(bar); }
    mbar_wait(bar,phase); phase^=1;
  }
  #pragma unroll 1
  for(int r=0;r<3*R;++r){
    long long s=clock64();
    if(lane==0){ _Pragma("unroll") for(int o=0;o<N;++o) cp_4x256b(taddr[o],sd); }
    long long e=clock64();
    acc2 += (e-s);
    if(lane==0){ sh_commit(bar); }
    mbar_wait(bar,phase); phase^=1;
  }
  uint32_t vb[1]; ld_32x32b_x1(base,vb); tm_wait_ld();
  sink[lane]=vb[0];
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if(lane==0){ out[0]=(unsigned long long)acc1; out[1]=(unsigned long long)acc2; out[2]=base; }
}

template<int N, int F>
__global__ void __launch_bounds__(32,1)
kShiftFFMix(unsigned long long* out, unsigned* sink, int R) {
  __shared__ __align__(16) uint32_t s_tb[4];
  __shared__ __align__(8)  uint64_t s_bar;
  const int lane = threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_tb[0];
  const uint32_t bar  = (uint32_t)__cvta_generic_to_shared(&s_bar);
  { uint32_t z[1]={0}; for(int c=0;c<(int)NCOLS;++c){ st_32x32b_x1(base+(uint32_t)c,z);} tm_wait_st(); }
  if (lane==0) mbar_init(bar,1);
  __syncwarp();
  uint32_t taddr[N];
  #pragma unroll
  for(int o=0;o<N;++o) taddr[o]=base+(uint32_t)(o*8);
  float a0=(float)sink[lane]+1.f,a1=a0+.5f,a2=a0+.25f,a3=a0+.125f,
        a4=a0+.0625f,a5=a0+2.f,a6=a0+3.f,a7=a0+5.f;
  const float b=1.0000001f, c=1e-7f;
  uint32_t phase=0;
  long long acc1=0, acc2=0;
  #pragma unroll 1
  for(int r=0;r<R;++r){
    long long s=clock64();
    _Pragma("unroll") for(int o=0;o<N;++o){
      if(lane==0) shift_down(taddr[o]);
      _Pragma("unroll") for(int j=0;j<F/8;++j){
        a0=fmaf(a0,b,c); a1=fmaf(a1,b,c); a2=fmaf(a2,b,c); a3=fmaf(a3,b,c);
        a4=fmaf(a4,b,c); a5=fmaf(a5,b,c); a6=fmaf(a6,b,c); a7=fmaf(a7,b,c); }
    }
    long long e=clock64();
    acc1 += (e-s);
    if(lane==0){ sh_commit(bar); }
    mbar_wait(bar,phase); phase^=1;
  }
  #pragma unroll 1
  for(int r=0;r<3*R;++r){
    long long s=clock64();
    _Pragma("unroll") for(int o=0;o<N;++o){
      if(lane==0) shift_down(taddr[o]);
      _Pragma("unroll") for(int j=0;j<F/8;++j){
        a0=fmaf(a0,b,c); a1=fmaf(a1,b,c); a2=fmaf(a2,b,c); a3=fmaf(a3,b,c);
        a4=fmaf(a4,b,c); a5=fmaf(a5,b,c); a6=fmaf(a6,b,c); a7=fmaf(a7,b,c); }
    }
    long long e=clock64();
    acc2 += (e-s);
    if(lane==0){ sh_commit(bar); }
    mbar_wait(bar,phase); phase^=1;
  }
  uint32_t vb[1]; ld_32x32b_x1(base,vb); tm_wait_ld();
  sink[lane]=vb[0] ^ (unsigned)(a0+a1+a2+a3+a4+a5+a6+a7);
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if(lane==0){ out[0]=(unsigned long long)acc1; out[1]=(unsigned long long)acc2; out[2]=base; }
}

template<int WITH>
__global__ void __launch_bounds__(32,1)
kShflSolo(unsigned long long* out, unsigned* sink, int R) {
  const int lane = threadIdx.x & 31;
  float a0=sink[lane]+1.0f,a1=a0+0.5f,a2=a0+0.25f,a3=a0+0.125f,
        a4=a0+0.0625f,a5=a0+2.0f,a6=a0+3.0f,a7=a0+5.0f;
  const float b=1.0000001f, c=1e-7f;
  uint32_t v = (uint32_t)lane + sink[32+lane];
  long long t0,t1,t2,t3;
  t0=clock64();
  #pragma unroll 1
  for(int r=0;r<R;++r){
    _Pragma("unroll") for(int j=0;j<6;++j){
      a0=fmaf(a0,b,c); a1=fmaf(a1,b,c); a2=fmaf(a2,b,c); a3=fmaf(a3,b,c);
      a4=fmaf(a4,b,c); a5=fmaf(a5,b,c); a6=fmaf(a6,b,c); a7=fmaf(a7,b,c);
    }
    if (WITH) v = __shfl_sync(0xffffffffu, v, (lane+1)&31);
  }
  t1=clock64();
  t2=clock64();
  #pragma unroll 1
  for(int r=0;r<3*R;++r){
    _Pragma("unroll") for(int j=0;j<6;++j){
      a0=fmaf(a0,b,c); a1=fmaf(a1,b,c); a2=fmaf(a2,b,c); a3=fmaf(a3,b,c);
      a4=fmaf(a4,b,c); a5=fmaf(a5,b,c); a6=fmaf(a6,b,c); a7=fmaf(a7,b,c);
    }
    if (WITH) v = __shfl_sync(0xffffffffu, v, (lane+1)&31);
  }
  t3=clock64();
  sink[64+lane] = (unsigned)(a0+a1+a2+a3+a4+a5+a6+a7) ^ v;
  if(lane==0){ out[0]=(unsigned long long)(t1-t0); out[1]=(unsigned long long)(t3-t2); out[2]=0ull; }
}

static const char* gpu(){ const char* e=getenv("CUDA_VISIBLE_DEVICES"); return e?e:"?"; }
typedef void (*KFn)(unsigned long long*, unsigned*, int);

struct Meas { double batch_med, batch_min, cv; int R; };
static Meas measure(KFn fn, unsigned long long* d_out, unsigned* d_sink, double minper){
  int R=64;
  fn<<<1,32>>>(d_out,d_sink,R); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
  unsigned long long h[3]; CK(cudaMemcpy(h,d_out,3*sizeof(unsigned long long),cudaMemcpyDeviceToHost));
  double per=(double)(h[1]-h[0])/(2.0*R); if(per<minper) per=minper;
  R=(int)std::min(std::max((long)(1.0e6/per),1024L),4000000L);
  std::vector<double> med; double mn=1e30;
  for(int m=0;m<6;++m){
    fn<<<1,32>>>(d_out,d_sink,R); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    CK(cudaMemcpy(h,d_out,3*sizeof(unsigned long long),cudaMemcpyDeviceToHost));
    if(h[2]!=0u){ fprintf(stderr,"ALLOC BASE 0x%llx != 0 - leak\n",(unsigned long long)h[2]); exit(3);}
    if(m==0) continue;
    double b=((double)h[1]-(double)h[0])/(2.0*R); med.push_back(b); mn=std::min(mn,b);
  }
  std::sort(med.begin(),med.end());
  double m0=med[med.size()/2], mean=0,var=0;
  for(double x:med) mean+=x; mean/=med.size();
  for(double x:med) var+=(x-mean)*(x-mean); var=std::sqrt(var/med.size());
  return {m0,mn,100.0*var/(mean>0?mean:1),R};
}

static FILE* g_csv=nullptr;
static void row(const char* fam,const char* op,const char* kind,int d,int sassf,
                double val,double aux,int R,double cv,const char* note){
  if(g_csv){ fprintf(g_csv,"%s,%s,%s,%d,%d,%.4f,%.4f,%d,%.2f,%s,%s\n",
             fam,op,kind,d,sassf,val,aux,R,cv,gpu(),note); fflush(g_csv);}
  printf("  %-11s %-4s %-16s d=%-2d : %10.4f  (aux %9.4f, R=%d, cv %.1f%%) %s\n",
         fam,op,kind,d,val,aux,R,cv,note);
}

struct LatRow { char label[72]; char kind[24]; double raw; double derived; int has_derived; };
static LatRow g_lrows[24]; static int g_nlrows=0;
static void lat_add(const char* label, const char* kind, double raw, double ld, int has_derived){
  if(g_nlrows>=24) return;
  snprintf(g_lrows[g_nlrows].label,72,"%s",label);
  snprintf(g_lrows[g_nlrows].kind,24,"%s",kind);
  g_lrows[g_nlrows].raw=raw; g_lrows[g_nlrows].derived=raw-ld;
  g_lrows[g_nlrows].has_derived=has_derived; ++g_nlrows;
}
static void lat_add_delta(const char* label, double delta){
  if(g_nlrows>=24) return;
  snprintf(g_lrows[g_nlrows].label,72,"%s",label);
  snprintf(g_lrows[g_nlrows].kind,24,"%s","delta");
  g_lrows[g_nlrows].raw=delta; g_lrows[g_nlrows].derived=0; g_lrows[g_nlrows].has_derived=0; ++g_nlrows;
}
static void lat_table(const char* instr, double ld, const char* ctx){
  printf("\n================ %s LATENCY (cy) ================\n", instr);
  printf("  context: %s\n", ctx);
  printf("  ld anchor measured THIS session: %.4f cy   (the subtrahend for every derived value)\n", ld);
  printf("  %-40s %-10s %10s %12s\n", "row", "kind", "raw", "derived");
  printf("  %-40s %-10s %10s %12s\n", "----------------------------------------","----------","----------","------------");
  for(int i=0;i<g_nlrows;++i){
    if(!strcmp(g_lrows[i].kind,"delta"))
      printf("  %-40s %-10s %10s %+12.4f\n", g_lrows[i].label, "delta", "-", g_lrows[i].raw);
    else if(g_lrows[i].has_derived)
      printf("  %-40s %-10s %10.4f %12.4f\n", g_lrows[i].label, g_lrows[i].kind, g_lrows[i].raw, g_lrows[i].derived);
    else
      printf("  %-40s %-10s %10.4f %12s\n", g_lrows[i].label, g_lrows[i].kind, g_lrows[i].raw, "-");
  }
  printf("  CANONICAL quoted row = the chain-derived value; handshake = cross-check.\n");
  printf("=================================================\n");
}

static void decompose_table(const char* fam, const char* op, double ld,
                            double b, double d, double f, double x){
  const double fence_alone = f - b, dep_alone = d - b, sum = b + fence_alone + dep_alone;
  printf("\n  FENCE / DEPENDENCY COST DECOMPOSITION (%s), each toggled independently\n", fam);
  printf("  ld anchor measured this session = %.4f cy (subtracted in the derived column)\n", ld);
  printf("  %-28s %12s %12s\n", "run", "raw cy", "derived cy");
  printf("  %-28s %12.4f %12.4f\n", "baseline",     b, b-ld);
  printf("  %-28s %12.4f %12.4f\n", "+fence",       f, f-ld);
  printf("  %-28s %12.4f %12.4f\n", "+dependency",  d, d-ld);
  printf("  %-28s %12.4f %12.4f\n", "+both",        x, x-ld);
  printf("  fence cost alone      = %+9.4f cy\n", fence_alone);
  printf("  dependency cost alone = %+9.4f cy\n", dep_alone);
  if (x < sum - 2.0) {
    const double absorbed = sum - x;
    printf("  combined %.2f < baseline+fence+dependency sum %.2f: %.2f cy is absorbed under the\n", x, sum, absorbed);
    if (absorbed >= fence_alone - 0.5)
      printf("  dependency stall -- the whole %.2f cy fence cost, and %.2f cy beyond it.\n",
             fence_alone, absorbed - fence_alone);
    else
      printf("  dependency stall -- part of the %.2f cy fence cost.\n", fence_alone);
  } else if (x > sum + 2.0) {
    printf("  combined %.2f > baseline+fence+dependency sum %.2f: the two costs compound.\n", x, sum);
  } else {
    printf("  combined %.2f matches the baseline+fence+dependency sum %.2f: the two costs simply add.\n", x, sum);
  }
  row(fam,op,"decompose_baseline",1,1,b,b-ld,0,0,"no fence, non-dependent consumer");
  row(fam,op,"decompose_fence",1,1,f,f-ld,0,0,"fence, non-dependent consumer");
  row(fam,op,"decompose_dependency",1,1,d,d-ld,0,0,"no fence, dependent consumer");
  row(fam,op,"decompose_both",1,1,x,x-ld,0,0,"fence + dependent consumer");
  row(fam,op,"fence_cost_alone",1,1,fence_alone,0,0,0,"+fence minus baseline");
  row(fam,op,"dependency_cost_alone",1,1,dep_alone,0,0,0,"+dependency minus baseline");
  row(fam,op,"combined_vs_sum",1,1,x-sum,sum,0,0,"combined minus the sum of the separate costs");
}

int main(int argc,char** argv){
  const char* mode = argc>1?argv[1]:"help";
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p,0));
  printf("=== shiftmat (%s) on %s, %d SMs, CUDA_VISIBLE_DEVICES=%s ===\n",
         mode,p.name,p.multiProcessorCount,gpu());
  unsigned long long* d_out; unsigned* d_sink;
  CK(cudaMalloc(&d_out,64*sizeof(unsigned long long)));
  CK(cudaMalloc(&d_sink,4096*sizeof(unsigned)));

  if(!strcmp(mode,"map")){
    if(argc<9){ fprintf(stderr,"map <csv> <NWG> <NC> <K> <who> <issLane> <issCol>\n"); return 1; }
    const char* csvp=argv[2];
    int NWG=atoi(argv[3]), NC=atoi(argv[4]), K=atoi(argv[5]), who=atoi(argv[6]);
    int issLane=atoi(argv[7]), issCol=atoi(argv[8]);
    size_t n = (size_t)NWG*128*NC;
    unsigned* d_rb; CK(cudaMalloc(&d_rb, n*sizeof(unsigned)));
    CK(cudaMemset(d_rb,0,n*sizeof(unsigned)));
    size_t shmem = 16;
    kMap<<<1, NWG*128, shmem>>>(d_rb, NWG, NC, K, who, issLane, issCol);
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    std::vector<unsigned> h(n); CK(cudaMemcpy(h.data(),d_rb,n*sizeof(unsigned),cudaMemcpyDeviceToHost));
    bool ex=false; { FILE* t=fopen(csvp,"r"); if(t){ex=true;fclose(t);} }
    g_csv=fopen(csvp,"a");
    if(!ex) fprintf(g_csv,"cfg,NWG,NC,K,who,issLane,issCol,wg,dst_row,dst_col,value,tag,src_row,src_col,gpu\n");
    char cfg[64]; snprintf(cfg,64,"NWG%d_K%d_who%d_L%d_C%d",NWG,K,who,issLane,issCol);
    for(int wg=0;wg<NWG;++wg) for(int rr=0;rr<128;++rr) for(int c=0;c<NC;++c){
      unsigned v=h[wg*128*NC + rr*NC + c]; int col=wg*NC+c;
      fprintf(g_csv,"%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,0x%08X,%d,%d,%d,%s\n",
        cfg,NWG,NC,K,who,issLane,issCol,wg,rr,col,v,
        dec_tag(v),dec_tag(v)?dec_row(v):-1,dec_tag(v)?dec_col(v):-1,gpu());
    }
    fflush(g_csv); fclose(g_csv);
    printf("-- summary cfg=%s col0 (wg0): dst_row : src_row(value) --\n",cfg);
    for(int rr=0;rr<128;++rr){ unsigned v=h[0*128*NC + rr*NC + 0];
      printf("  r%-3d: %s src_row=%-3d (0x%08X)%s\n", rr, dec_tag(v)?"TAG":"---",
             dec_tag(v)?dec_row(v):-1, v, (rr==31||rr==32||rr==63||rr==64||rr==95||rr==96)?"  <-- boundary":"");
    }
    CK(cudaFree(d_rb));
    return 0;
  }

  if(!strcmp(mode,"chain") || !strcmp(mode,"handshake") || !strcmp(mode,"decompose")){
    const char* csvp=argc>2?argv[2]:nullptr;
    if(csvp){ bool ex=false; FILE* t=fopen(csvp,"r"); if(t){ex=true;fclose(t);}
      g_csv=fopen(csvp,"a"); if(!ex) fprintf(g_csv,"family,op,kind,d,sassf,value_cy,aux,R,cv_pct,gpu,note\n"); }
    Meas ma=measure((KFn)kLdAnchor,d_out,d_sink,1.0);
    const double ld=ma.batch_med;
    row("ld_anchor","ld","sync_chain",1,1,ld,0,ma.R,ma.cv,"session ld anchor (.32x32b.x1); the subtrahend");
    printf("ld_anchor (this session)   = %10.4f cy   [subtrahend for every derived row]\n", ld);

    const bool want_fence = (getenv("RECEM_FENCE") && atoi(getenv("RECEM_FENCE"))!=0);
    if(!strcmp(mode,"chain")){
      Meas m  = want_fence ? measure((KFn)kShiftChainV<true,true>,d_out,d_sink,5.0)
                           : measure((KFn)kShiftChainV<false,true>,d_out,d_sink,5.0);
      lat_add(want_fence?"chain (dependent consumer, fence ON)":"chain (dependent consumer)","chain",m.batch_med,ld,1);
      row("shift","sh","chain_raw",1,1,m.batch_med,0,m.R,m.cv,"shift+commit+wait+dependent ld");
      row("shift","sh","chain_derived",1,1,m.batch_med-ld,ld,m.R,m.cv,"CANONICAL: raw - session ld anchor");
      lat_table("tcgen05.shift.down", ld, want_fence?"mode=chain fence=ON":"mode=chain fence=OFF");
    } else if(!strcmp(mode,"handshake")){
      Meas m  = want_fence ? measure((KFn)kShiftChainV<true,false>,d_out,d_sink,5.0)
                           : measure((KFn)kShiftChainV<false,false>,d_out,d_sink,5.0);
      lat_add(want_fence?"handshake (non-dependent, fence ON)":"handshake (non-dependent)","handshake",m.batch_med,ld,1);
      row("shift","sh","handshake_raw",1,1,m.batch_med,0,m.R,m.cv,"completion path, non-dependent consumer");
      row("shift","sh","handshake_derived",1,1,m.batch_med-ld,ld,m.R,m.cv,"CROSS-CHECK of the chain row");
      lat_table("tcgen05.shift.down", ld, want_fence?"mode=handshake fence=ON":"mode=handshake fence=OFF");
    } else {
      Meas v0=measure((KFn)kShiftChainV<false,false>,d_out,d_sink,5.0);
      Meas v1=measure((KFn)kShiftChainV<false,true >,d_out,d_sink,5.0);
      Meas v2=measure((KFn)kShiftChainV<true ,false>,d_out,d_sink,5.0);
      Meas v3=measure((KFn)kShiftChainV<true ,true >,d_out,d_sink,5.0);
      lat_add("handshake (non-dependent, fence OFF)","handshake",v0.batch_med,ld,1);
      lat_add("chain (dependent consumer, fence OFF)","chain",   v1.batch_med,ld,1);
      lat_add("handshake (non-dependent, fence ON)","handshake", v2.batch_med,ld,1);
      lat_add("chain (dependent consumer, fence ON)","chain",    v3.batch_med,ld,1);
      lat_add_delta("fence cost alone",  v2.batch_med-v0.batch_med);
      lat_add_delta("fence cost with dependency present",      v3.batch_med-v1.batch_med);
      lat_add_delta("dependency cost alone", v1.batch_med-v0.batch_med);
      lat_add_delta("combined minus the sum of the separate costs", v3.batch_med-v2.batch_med-v1.batch_med+v0.batch_med);
      lat_table("tcgen05.shift.down", ld, "mode=decompose (fence and dependency toggled independently)");
      decompose_table("shift","sh",ld,v0.batch_med,v1.batch_med,v2.batch_med,v3.batch_med);
    }
    if(g_csv) fclose(g_csv);
    return 0;
  }

  if(!strcmp(mode,"sweep")){
    const char* csvp=argc>2?argv[2]:nullptr;
    if(csvp){ bool ex=false; FILE* t=fopen(csvp,"r"); if(t){ex=true;fclose(t);}
      g_csv=fopen(csvp,"a"); if(!ex) fprintf(g_csv,"family,op,kind,d,sassf,value_cy,aux,R,cv_pct,gpu,note\n"); }
    Meas ma=measure((KFn)kLdAnchor,d_out,d_sink,1.0);
    row("ld_anchor","ld","sync_chain",1,1,ma.batch_med,0,ma.R,ma.cv,"pure .32x32b.x1 chain (must=30.50+-0.5)");
    double ldanchor=ma.batch_med;
    Meas mc=measure((KFn)kShiftChain,d_out,d_sink,5.0);
    row("shift","sh","chain_raw",1,1,mc.batch_med,0,mc.R,mc.cv,"shift+commit+mbar_wait+ld dep chain");
    row("shift","sh","lat_minus_ld",1,1,mc.batch_med-ldanchor,ldanchor,mc.R,mc.cv,"chain_raw - same-binary ld anchor");
    printf("-- shift issue sweep (STRIDE=32) --\n");
    KFn issK[6]={(KFn)kShiftIssue<1,32>,(KFn)kShiftIssue<2,32>,(KFn)kShiftIssue<3,32>,
                 (KFn)kShiftIssue<4,32>,(KFn)kShiftIssue<6,32>,(KFn)kShiftIssue<8,32>};
    int dvals[6]={1,2,3,4,6,8};
    std::vector<int> ds; std::vector<double> tv;
    for(int i=0;i<6;++i){ Meas m=measure(issK[i],d_out,d_sink,5.0);
      printf("   shift d=%-2d batch=%.3f cy (%.3f/op)\n",dvals[i],m.batch_med,m.batch_med/dvals[i]);
      ds.push_back(dvals[i]); tv.push_back(m.batch_med);
      char nb[48]; snprintf(nb,48,"issue batch d=%d",dvals[i]);
      row("shift","sh","issue_batch",dvals[i],1,m.batch_med,m.batch_med/dvals[i],m.R,m.cv,nb);
    }
    std::vector<double> mg; for(size_t i=2;i+1<ds.size();++i) mg.push_back((tv[i+1]-tv[i])/(ds[i+1]-ds[i]));
    std::sort(mg.begin(),mg.end()); double slope=mg[mg.size()/2];
    row("shift","sh","issue_marginal",8,1,slope,tv[0],0,0,"marginal cy/op large-d (blocking if ~= chain_raw)");
    printf("-- shift stream sweep (STRIDE=8, single warp, no in-loop commit) --\n");
    KFn strK[5]={(KFn)kShiftStream<1,8>,(KFn)kShiftStream<2,8>,(KFn)kShiftStream<4,8>,
                 (KFn)kShiftStream<8,8>,(KFn)kShiftStream<16,8>};
    int bvals[5]={1,2,4,8,16};
    std::vector<int> bs; std::vector<double> bt;
    for(int i=0;i<5;++i){ Meas m=measure(strK[i],d_out,d_sink,1.0);
      double cyop=m.batch_med/bvals[i];
      printf("   stream B=%-2d batch=%.3f cy (%.3f/op, %.2f B/cy@4096)\n",bvals[i],m.batch_med,cyop,4096.0/cyop);
      bs.push_back(bvals[i]); bt.push_back(m.batch_med);
      char nb[64]; snprintf(nb,64,"stream fire&forget B=%d cy/shift=%.3f",bvals[i],cyop);
      row("shift","sh","stream_batch",bvals[i],1,m.batch_med,cyop,m.R,m.cv,nb);
    }
    { std::vector<double> sm; for(size_t i=bs.size()>=3?bs.size()-3:0;i+1<bs.size();++i)
        sm.push_back((bt[i+1]-bt[i])/(bs[i+1]-bs[i]));
      std::sort(sm.begin(),sm.end()); double sus=sm[sm.size()/2];
      row("shift","sh","stream_sustained_cyop",16,1,sus,4096.0/sus,0,0,"asymptotic cy/shift; B/cy@4096(128lane*8col)");
      row("shift","sh","stream_sustained_Bcy_SMSP",16,1,1024.0/sus,sus,0,0,"per-active-quadrant 1024B/shift / cy-per-shift");
    }
    if(g_csv) fclose(g_csv);
    return 0;
  }

  if(!strcmp(mode,"env")){
    const char* csvp=argc>2?argv[2]:nullptr;
    if(csvp){ bool ex=false; FILE* t=fopen(csvp,"r"); if(t){ex=true;fclose(t);}
      g_csv=fopen(csvp,"a"); if(!ex) fprintf(g_csv,"family,op,kind,d,sassf,value_cy,aux,R,cv_pct,gpu,note\n"); }
    const int BATCH=4, STRIDE=8;
    int nwlist[6]={1,2,4,8,16,0}; int nn=5;
    if(argc>3){ nn=0; char* s=strdup(argv[3]); for(char* t=strtok(s,",");t&&nn<6;t=strtok(nullptr,",")) nwlist[nn++]=atoi(t); }
    unsigned long long* d_ts; CK(cudaMalloc(&d_ts, 64*sizeof(unsigned long long)));
    for(int i=0;i<nn;++i){ int nw=nwlist[i]; if(nw<=0) continue;
      int R=200000;
      kShiftEnv<BATCH,STRIDE><<<1,nw*32>>>(d_ts,d_sink,1000,nw); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
      std::vector<double> rates;
      for(int m=0;m<6;++m){
        kShiftEnv<BATCH,STRIDE><<<1,nw*32>>>(d_ts,d_sink,R,nw); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
        unsigned long long ts[64]; CK(cudaMemcpy(ts,d_ts,64*sizeof(unsigned long long),cudaMemcpyDeviceToHost));
        unsigned long long mint=~0ull,maxt=0; for(int w=0;w<nw;++w){ mint=std::min(mint,ts[w*2+0]); maxt=std::max(maxt,ts[w*2+1]); }
        double span=(double)(maxt-mint);
        double shifts=(double)nw*BATCH*R;
        double bytes_sm=shifts*4096.0;
        if(m==0) continue;
        rates.push_back(bytes_sm/span);
      }
      std::sort(rates.begin(),rates.end());
      double rmed=rates[rates.size()/2];
      char nb[80]; snprintf(nb,80,"envelope per-SM B/cy nwarp=%d BATCH=%d (4096B/shift,128lane*8col)",nw,BATCH);
      row("shift","sh","env_Bcy_SM",nw,1,rmed,rmed/1024.0,R,0,nb);
      printf("   env nwarp=%-2d : %.1f B/cy/SM  (%.1f B/cy/SMSP-equiv)\n",nw,rmed,rmed/4.0);
    }
    CK(cudaFree(d_ts));
    if(g_csv) fclose(g_csv);
    return 0;
  }

  if(!strcmp(mode,"ff")){
    const char* csvp=argc>2?argv[2]:nullptr;
    if(csvp){ bool ex=false; FILE* t=fopen(csvp,"r"); if(t){ex=true;fclose(t);}
      g_csv=fopen(csvp,"a"); if(!ex) fprintf(g_csv,"family,op,kind,d,sassf,value_cy,aux,R,cv_pct,gpu,note\n"); }
    int nvals[6]={0,1,2,4,8,16};
    printf("-- shift issue_ff sweep (burst from empty queue, drain outside window) --\n");
    KFn shK[6]={(KFn)kShiftIssueFF<0,8>,(KFn)kShiftIssueFF<1,8>,(KFn)kShiftIssueFF<2,8>,
                (KFn)kShiftIssueFF<4,8>,(KFn)kShiftIssueFF<8,8>,(KFn)kShiftIssueFF<16,8>};
    std::vector<int> ns; std::vector<double> tv;
    for(int i=0;i<6;++i){ Meas m=measure(shK[i],d_out,d_sink,1.0);
      ns.push_back(nvals[i]); tv.push_back(m.batch_med);
      double occ = nvals[i]>0 ? (m.batch_med-tv[0])/nvals[i] : 0.0;
      printf("   shift ffN=%-2d rep=%.3f cy  (abs/op vs N0 = %.3f)\n",nvals[i],m.batch_med,occ);
      char nb[80]; snprintf(nb,80,"ff burst N=%d rep-cy; aux=(T-T0)/N abs occ",nvals[i]);
      row("shift","sh","issue_ff",nvals[i],1,m.batch_med,occ,m.R,m.cv,nb);
    }
    { std::vector<double> mg; for(size_t i=2;i+1<ns.size();++i) mg.push_back((tv[i+1]-tv[i])/(ns[i+1]-ns[i]));
      std::sort(mg.begin(),mg.end()); double slope=mg[mg.size()/2];
      row("shift","sh","issue_ff_occ",16,1,slope,tv[0],0,0,"ff marginal cy/op large-N; aux=N0 clockpair overhead");
      printf("   shift FF issue occupancy = %.3f cy/op (clockpair overhead %.2f cy)\n",slope,tv[0]); }
    printf("-- cp(.4x256b) issue_ff sweep --\n");
    KFn cpK[6]={(KFn)kCpIssueFF<0>,(KFn)kCpIssueFF<1>,(KFn)kCpIssueFF<2>,
                (KFn)kCpIssueFF<4>,(KFn)kCpIssueFF<8>,(KFn)kCpIssueFF<16>};
    std::vector<int> cns; std::vector<double> ctv;
    for(int i=0;i<6;++i){ Meas m=measure(cpK[i],d_out,d_sink,1.0);
      cns.push_back(nvals[i]); ctv.push_back(m.batch_med);
      double occ = nvals[i]>0 ? (m.batch_med-ctv[0])/nvals[i] : 0.0;
      printf("   cp    ffN=%-2d rep=%.3f cy  (abs/op vs N0 = %.3f)\n",nvals[i],m.batch_med,occ);
      char nb[80]; snprintf(nb,80,"ff burst N=%d rep-cy .4x256b; aux=(T-T0)/N abs occ",nvals[i]);
      row("cp_4x256b","cp","issue_ff",nvals[i],1,m.batch_med,occ,m.R,m.cv,nb);
    }
    { std::vector<double> mg; for(size_t i=2;i+1<cns.size();++i) mg.push_back((ctv[i+1]-ctv[i])/(cns[i+1]-cns[i]));
      std::sort(mg.begin(),mg.end()); double slope=mg[mg.size()/2];
      row("cp_4x256b","cp","issue_ff_occ",16,1,slope,ctv[0],0,0,"ff marginal cy/op large-N; aux=N0 clockpair overhead");
      printf("   cp    FF issue occupancy = %.3f cy/op (clockpair overhead %.2f cy)\n",slope,ctv[0]); }
    printf("-- ff_mix breakdown (N=4 shifts, F FMAs interleaved after each) --\n");
    { int fv[4]={0,8,16,32};
      KFn mixK[4]={(KFn)kShiftFFMix<4,0>,(KFn)kShiftFFMix<4,8>,(KFn)kShiftFFMix<4,16>,(KFn)kShiftFFMix<4,32>};
      double t0v=0;
      for(int i=0;i<4;++i){ Meas m=measure(mixK[i],d_out,d_sink,1.0);
        if(i==0) t0v=m.batch_med;
        printf("   mix N=4 F=%-2d rep=%.3f cy (delta vs F0 = %+.3f, %d FMAs would cost ~%.0f cy alone)\n",
               fv[i],m.batch_med,m.batch_med-t0v,4*fv[i],4*fv[i]*1.34);
        char nb[96]; snprintf(nb,96,"mix N=4 F=%d FMA-between-shifts; aux=delta vs F=0 (absorbed if ~0)",fv[i]);
        row("shift","sh","ff_mix",fv[i],1,m.batch_med,m.batch_med-t0v,m.R,m.cv,nb);
      } }
    printf("-- shfl solo (1 shfl vs FMA-filler baseline) --\n");
    { Meas m0=measure((KFn)kShflSolo<0>,d_out,d_sink,1.0);
      Meas m1=measure((KFn)kShflSolo<1>,d_out,d_sink,1.0);
      double occ=m1.batch_med-m0.batch_med;
      printf("   filler=%.3f cy/rep, +1shfl=%.3f cy/rep -> shfl solo occupancy %.3f cy\n",
             m0.batch_med,m1.batch_med,occ);
      row("shfl","sf","solo_base",0,1,m0.batch_med,0,m0.R,m0.cv,"48-FFMA filler rep, no shfl");
      row("shfl","sf","solo_with",1,1,m1.batch_med,m0.batch_med,m1.R,m1.cv,"48-FFMA filler + 1 shfl.sync.idx");
      row("shfl","sf","solo_occ",1,1,occ,0,0,0,"isolated shfl issue occupancy = with-without"); }
    if(g_csv) fclose(g_csv);
    return 0;
  }

  if(!strcmp(mode,"count")){
    if(argc<5){ fprintf(stderr,"count <kind chain|issue|ld_anchor> <d> <R>\n"); return 1; }
    const char* kind=argv[2]; int d=atoi(argv[3]); int R=atoi(argv[4]);
    if(!strcmp(kind,"chain")) kShiftChain<<<1,32>>>(d_out,d_sink,R);
    else if(!strcmp(kind,"v0")) kShiftChainV<false,false><<<1,32>>>(d_out,d_sink,R);
    else if(!strcmp(kind,"v1")) kShiftChainV<false,true ><<<1,32>>>(d_out,d_sink,R);
    else if(!strcmp(kind,"v2")) kShiftChainV<true ,false><<<1,32>>>(d_out,d_sink,R);
    else if(!strcmp(kind,"v3")) kShiftChainV<true ,true ><<<1,32>>>(d_out,d_sink,R);
    else if(!strcmp(kind,"ld_anchor")) kLdAnchor<<<1,32>>>(d_out,d_sink,R);
    else if(!strcmp(kind,"stream")){
      if(d==1)kShiftStream<1,8><<<1,32>>>(d_out,d_sink,R);
      else if(d==2)kShiftStream<2,8><<<1,32>>>(d_out,d_sink,R);
      else if(d==4)kShiftStream<4,8><<<1,32>>>(d_out,d_sink,R);
      else if(d==8)kShiftStream<8,8><<<1,32>>>(d_out,d_sink,R);
      else kShiftStream<16,8><<<1,32>>>(d_out,d_sink,R);
    }
    else if(!strcmp(kind,"issue_ff")){
      if(d==1)kShiftIssueFF<1,8><<<1,32>>>(d_out,d_sink,R);
      else if(d==2)kShiftIssueFF<2,8><<<1,32>>>(d_out,d_sink,R);
      else if(d==4)kShiftIssueFF<4,8><<<1,32>>>(d_out,d_sink,R);
      else if(d==8)kShiftIssueFF<8,8><<<1,32>>>(d_out,d_sink,R);
      else kShiftIssueFF<16,8><<<1,32>>>(d_out,d_sink,R);
    }
    else if(!strcmp(kind,"cp_ff")){
      if(d==1)kCpIssueFF<1><<<1,32>>>(d_out,d_sink,R);
      else if(d==2)kCpIssueFF<2><<<1,32>>>(d_out,d_sink,R);
      else if(d==4)kCpIssueFF<4><<<1,32>>>(d_out,d_sink,R);
      else if(d==8)kCpIssueFF<8><<<1,32>>>(d_out,d_sink,R);
      else kCpIssueFF<16><<<1,32>>>(d_out,d_sink,R);
    }
    else {
      if(d==1)kShiftIssue<1,32><<<1,32>>>(d_out,d_sink,R);
      else if(d==2)kShiftIssue<2,32><<<1,32>>>(d_out,d_sink,R);
      else if(d==4)kShiftIssue<4,32><<<1,32>>>(d_out,d_sink,R);
      else if(d==8)kShiftIssue<8,32><<<1,32>>>(d_out,d_sink,R);
      else kShiftIssue<4,32><<<1,32>>>(d_out,d_sink,R);
    }
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    return 0;
  }

  fprintf(stderr,"modes: map | sweep | count\n");
  return 1;
}
