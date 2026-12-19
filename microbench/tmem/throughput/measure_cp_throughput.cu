// Sustained throughput of tcgen05.cp, the copy from shared memory to TMEM.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <unistd.h>
#include "../../common/shape_ops.cuh"

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(2);} } while(0)

#ifdef NSM_OVERRIDE
constexpr int   NSM   = NSM_OVERRIDE;
#else
constexpr int   NSM   = 148;
#endif
constexpr int   MAXW  = 16;
constexpr int   NCOLS = 512;
constexpr int   SRCW  = 1024;
constexpr int   COLS_PER_CP = 8;
constexpr int   BALLAST_BYTES = 131584;

template<int S> struct Sh;
template<> struct Sh<0>{ static constexpr int BYTES=32;   static constexpr uint32_t LBO=16;   static constexpr uint32_t SBO=256; };
template<> struct Sh<2>{ static constexpr int BYTES=4096; static constexpr uint32_t LBO=2048; static constexpr uint32_t SBO=128; };
static const char* shName(int s){ return s==0?"4x256b":"128x256b"; }
static int shBytes(int s){ return s==0?32:4096; }
static uint32_t shLBO(int s){ return s==0?16u:2048u; }
static uint32_t shSBO(int s){ return s==0?256u:128u; }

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
template<int S> __device__ __forceinline__ void cp(uint32_t taddr, uint64_t sd);
template<> __device__ __forceinline__ void cp<0>(uint32_t a, uint64_t sd){
  asm volatile("tcgen05.cp.cta_group::1.4x256b [%0], %1;" :: "r"(a),"l"(sd):"memory"); }
template<> __device__ __forceinline__ void cp<2>(uint32_t a, uint64_t sd){
  asm volatile("tcgen05.cp.cta_group::1.128x256b [%0], %1;" :: "r"(a),"l"(sd):"memory"); }

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt){
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar),"r"(cnt):"memory"); }
__device__ __forceinline__ void cp_commit(uint32_t bar){
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :: "r"(bar):"memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t phase){
  uint32_t done=0;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2;"
                 " selp.u32 %0,1,0,p; }" : "=r"(done) : "r"(bar),"r"(phase) : "memory");
  } while(!done);
}
__device__ __forceinline__ void ld_s4(float* d, uint32_t a) {
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]):"r"(a)); }
__device__ __forceinline__ uint32_t smid_(){ uint32_t x; asm volatile("mov.u32 %0,%%smid;":"=r"(x)); return x; }

__host__ __device__ __forceinline__ uint32_t srcw(uint32_t warp, uint32_t widx){
  return (0x5A000000u | (widx & 0x1FFFFFu)) ^ ((warp+1u) * 2654435761u);
}
__host__ __device__ __forceinline__ uint32_t exp128(uint32_t w, uint32_t L, uint32_t c){
  uint32_t word = (c<4) ? (4u*L + c) : (512u + 4u*L + (c-4u));
  return srcw(w, word);
}

struct Tele { uint64_t t0,t1; uint32_t fold, ok; };

template<int S,int W,int K>
__global__ void __launch_bounds__(W*32,1)
kStream(int iters, Tele* tele, uint32_t* smids, uint32_t* sink){
  extern __shared__ __align__(16) unsigned char dyn[];
  __shared__ __align__(1024) uint32_t s_src[W*SRCW];
  __shared__ __align__(16)   uint32_t s_tb[4];
  __shared__ __align__(8)    uint64_t s_bar[W];
  (void)dyn;
  const int tid=(int)threadIdx.x, warp=tid>>5, lane=tid&31;
  if(tid==0) smids[blockIdx.x]=smid_();

  for(int i=lane;i<SRCW;i+=32) s_src[warp*SRCW+i]=srcw((uint32_t)warp,(uint32_t)i);

  if(warp==0){ tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]),NCOLS); tm_relinquish(); }
  __syncthreads();
  const uint32_t base=s_tb[0];
  const uint32_t bar=(uint32_t)__cvta_generic_to_shared(&s_bar[warp]);
  if(lane==0) mbar_init(bar,1);

  constexpr int BAND  = NCOLS / W;
  constexpr int NSLOT = BAND / COLS_PER_CP;
  const uint32_t colbase=(uint32_t)(warp*BAND);
  const uint32_t sa=(uint32_t)__cvta_generic_to_shared(&s_src[warp*SRCW]);
  const uint64_t sd=make_desc(sa, Sh<S>::LBO, Sh<S>::SBO, 0);
  __syncwarp();

  uint32_t phase=0;
  uint64_t t0=0,t1=0;
  if(lane==0){
    t0=tm_clock64();
    #pragma unroll 1
    for(int it=0; it<iters; ++it){
      #pragma unroll
      for(int k=0;k<K;++k){
        const uint32_t col=colbase + (uint32_t)((k%NSLOT)*COLS_PER_CP);
        cp<S>(base+col, sd);
      }
      cp_commit(bar);
      mbar_wait(bar,phase); phase^=1;
    }
    t1=tm_clock64();
  }

  uint32_t rb[1]={0};
  const uint32_t q=(uint32_t)(warp&3);
  ld_32x32b_x1(base + (q*32u<<16) + colbase, rb); tm_wait_ld();
  sink[(size_t)blockIdx.x*MAXW*32 + warp*32 + lane]=rb[0];

  if(lane==0){ tele[(size_t)blockIdx.x*MAXW+warp]={t0,t1,rb[0],(uint32_t)(base==0?1:0)}; }
  __syncthreads();
  if(warp==0) tm_dealloc(base,NCOLS);
}

template<int S,int W>
__global__ void __launch_bounds__(W*32,1)
kVerify(uint32_t* out ){
  __shared__ __align__(1024) uint32_t s_src[W*SRCW];
  __shared__ __align__(16)   uint32_t s_tb[4];
  __shared__ __align__(8)    uint64_t s_bar[W];
  const int tid=(int)threadIdx.x, warp=tid>>5, lane=tid&31;
  for(int i=lane;i<SRCW;i+=32) s_src[warp*SRCW+i]=srcw((uint32_t)warp,(uint32_t)i);
  if(warp==0){ tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]),NCOLS); tm_relinquish(); }
  __syncthreads();
  const uint32_t base=s_tb[0];
  const uint32_t bar=(uint32_t)__cvta_generic_to_shared(&s_bar[warp]);
  if(lane==0) mbar_init(bar,1);
  constexpr int BAND  = NCOLS / W;
  constexpr int NSLOT = BAND / COLS_PER_CP;
  const uint32_t colbase=(uint32_t)(warp*BAND);
  const uint32_t sa=(uint32_t)__cvta_generic_to_shared(&s_src[warp*SRCW]);
  const uint64_t sd=make_desc(sa, Sh<S>::LBO, Sh<S>::SBO, 0);
  __syncwarp();
  if(lane==0){
    #pragma unroll
    for(int s=0;s<NSLOT;++s) cp<S>(base+colbase+(uint32_t)(s*COLS_PER_CP), sd);
    cp_commit(bar);
  }
  mbar_wait(bar,0);
  __syncwarp();
  const uint32_t q=(uint32_t)(warp&3);
  #pragma unroll
  for(int c=0;c<8;++c){ uint32_t v[1]; ld_32x32b_x1(base+(q*32u<<16)+colbase+(uint32_t)c, v); tm_wait_ld();
    out[((size_t)warp*8+c)*32+lane]=v[0]; }
  __syncthreads();
  if(warp==0) tm_dealloc(base,NCOLS);
}

template<int S,int W_CP,int K>
__global__ void __launch_bounds__(16*32,1)
kDiscrim(int iters_cp, int iters_lds, int cpOn, int ldsOn, float coefA,
         const float* __restrict__ d_src, Tele* tele, uint32_t* smids, uint32_t* sink){
  extern __shared__ __align__(16) unsigned char dyn[];
  __shared__ __align__(1024) uint32_t s_src[W_CP*SRCW];
  __shared__ __align__(16)   float    s_tile[4096];
  __shared__ __align__(16)   uint32_t s_tb[4];
  __shared__ __align__(8)    uint64_t s_bar[W_CP>0?W_CP:1];
  (void)dyn;
  const int tid=(int)threadIdx.x, warp=tid>>5, lane=tid&31;
  if(tid==0) smids[blockIdx.x]=smid_();
  const bool cpWarp  = (warp<W_CP);
  const bool ldsWarp = (warp>=8 && warp<16);

  if(cpWarp) for(int i=lane;i<SRCW;i+=32) s_src[warp*SRCW+i]=srcw((uint32_t)warp,(uint32_t)i);
  for(int i=tid;i<4096;i+=16*32) s_tile[i]=d_src[i];
  if(warp==0){ tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]),NCOLS); tm_relinquish(); }
  __syncthreads();
  const uint32_t base=s_tb[0];

  uint64_t t0=0,t1=0; uint32_t foldv=0;
  if(cpWarp && cpOn){
    const uint32_t bar=(uint32_t)__cvta_generic_to_shared(&s_bar[warp]);
    if(lane==0) mbar_init(bar,1);
    constexpr int BAND  = NCOLS / (W_CP>0?W_CP:1);
    constexpr int NSLOT = BAND / COLS_PER_CP;
    const uint32_t colbase=(uint32_t)(warp*BAND);
    const uint32_t sa=(uint32_t)__cvta_generic_to_shared(&s_src[warp*SRCW]);
    const uint64_t sd=make_desc(sa, Sh<S>::LBO, Sh<S>::SBO, 0);
    __syncwarp();
    uint32_t phase=0;
    if(lane==0){
      t0=tm_clock64();
      #pragma unroll 1
      for(int it=0; it<iters_cp; ++it){
        #pragma unroll
        for(int k=0;k<K;++k) cp<S>(base+colbase+(uint32_t)((k%NSLOT)*COLS_PER_CP), sd);
        cp_commit(bar);
        mbar_wait(bar,phase); phase^=1;
      }
      t1=tm_clock64();
    }
    uint32_t rb[1]={0}; const uint32_t q=(uint32_t)(warp&3);
    ld_32x32b_x1(base+(q*32u<<16)+colbase, rb); tm_wait_ld(); foldv=rb[0];
  } else if(ldsWarp && ldsOn){
    const uint32_t tbase=(uint32_t)__cvta_generic_to_shared(s_tile) + (uint32_t)(lane*16);
    uint32_t poff=0; float a0=0,a1=0,a2=0,a3=0;
    t0=tm_clock64();
    for(int it=0; it<iters_lds; ++it){
      float tmp[4]; ld_s4(tmp, tbase + poff*4u);
      a0=fmaf(coefA,tmp[0],a0); a1=fmaf(coefA,tmp[1],a1);
      a2=fmaf(coefA,tmp[2],a2); a3=fmaf(coefA,tmp[3],a3);
      poff=(poff+128u)&2047u;
    }
    t1=tm_clock64();
    foldv=__float_as_uint(((a0+a1)+a2)+a3);
  }
  sink[(size_t)blockIdx.x*MAXW*32 + warp*32 + lane]=foldv;
  if(lane==0) tele[(size_t)blockIdx.x*MAXW+warp]={t0,t1,foldv,(uint32_t)(base==0?1:0)};
  __syncthreads();
  if(warp==0) tm_dealloc(base,NCOLS);
}

static const char* gpu(){ const char* e=getenv("CUDA_VISIBLE_DEVICES"); return e?e:"?"; }
static double median(std::vector<double> v){ if(v.empty())return 0; std::sort(v.begin(),v.end()); return v[v.size()/2]; }

struct Buffers {
  Tele* tele; uint32_t* smid; uint32_t* sink; uint32_t* vout; float* src;
  Buffers(){
    CK(cudaMalloc(&tele,(size_t)NSM*MAXW*sizeof(Tele)));
    CK(cudaMalloc(&smid,(size_t)NSM*sizeof(uint32_t)));
    CK(cudaMalloc(&sink,(size_t)NSM*MAXW*32*sizeof(uint32_t)));
    CK(cudaMalloc(&vout,(size_t)MAXW*8*32*sizeof(uint32_t)));
    CK(cudaMalloc(&src,4096*sizeof(float)));
    std::vector<float> h(4096);
    for(int i=0;i<4096;++i) h[i]=(float)((i*1103515245u+12345u)&0xFFFFu)/65536.0f-0.5f;
    CK(cudaMemcpy(src,h.data(),4096*4,cudaMemcpyHostToDevice));
  }
};
static Buffers* g_b;
static std::vector<float> g_hsrc;

struct Env { double env_med, env_min, env_max, cv, pw_mean, env_cy_med; int covered; uint32_t bad; };
static Env envelope(std::vector<Tele>& ht, std::vector<uint32_t>& smids,
                    const std::vector<int>& activeWarps, double blk_bytes, double warp_bytes){
  Env e{}; std::vector<double> rates, cys, pws; uint32_t bad=0;
  { std::vector<uint32_t> u(smids); std::sort(u.begin(),u.end());
    e.covered=(int)(std::unique(u.begin(),u.end())-u.begin()); }
  for(int blk=0;blk<NSM;++blk){
    uint64_t mint0=~0ull,maxt1=0; int nact=0;
    for(int w: activeWarps){ const Tele& t=ht[(size_t)blk*MAXW+w];
      if(t.ok!=1) bad|=2;
      if(t.t1<=t.t0) continue;
      if(t.t0<mint0) mint0=t.t0; if(t.t1>maxt1) maxt1=t.t1; ++nact;
      pws.push_back(warp_bytes/(double)(t.t1-t.t0)); }
    if(nact==0||maxt1<=mint0) continue;
    double cy=(double)(maxt1-mint0);
    rates.push_back(blk_bytes/cy); cys.push_back(cy);
  }
  std::sort(rates.begin(),rates.end());
  e.env_med=median(rates); e.env_cy_med=median(cys);
  e.env_min=rates.empty()?0:rates.front(); e.env_max=rates.empty()?0:rates.back();
  double m=0; for(double x:pws) m+=x; e.pw_mean=pws.empty()?0:m/pws.size();
  e.bad=bad; return e;
}

typedef void(*StreamFn)(int,Tele*,uint32_t*,uint32_t*);
template<int S,int W,int K> static StreamFn streamFn(){ return kStream<S,W,K>; }
static bool getStream(int S,int W,int K,StreamFn& fn,int& launchWarps){
  launchWarps=W;
  #define PICK(s,w,k) if(S==s&&W==w&&K==k){ fn=streamFn<s,w,k>(); return true; }
  PICK(0,1,32)PICK(0,1,64)PICK(0,1,128)PICK(0,2,32)PICK(0,2,64)PICK(0,2,128)
  PICK(0,4,32)PICK(0,4,64)PICK(0,4,128)PICK(0,8,32)PICK(0,8,64)PICK(0,8,128)
  PICK(2,1,32)PICK(2,1,64)PICK(2,1,128)PICK(2,2,32)PICK(2,2,64)PICK(2,2,128)
  PICK(2,4,32)PICK(2,4,64)PICK(2,4,128)PICK(2,8,32)PICK(2,8,64)PICK(2,8,128)
  #undef PICK
  return false;
}
static void cfgStreamAttr(){
  #define CFG(s,w,k) CK(cudaFuncSetAttribute(kStream<s,w,k>,cudaFuncAttributeMaxDynamicSharedMemorySize,BALLAST_BYTES));
  CFG(0,1,32)CFG(0,1,64)CFG(0,1,128)CFG(0,2,32)CFG(0,2,64)CFG(0,2,128)
  CFG(0,4,32)CFG(0,4,64)CFG(0,4,128)CFG(0,8,32)CFG(0,8,64)CFG(0,8,128)
  CFG(2,1,32)CFG(2,1,64)CFG(2,1,128)CFG(2,2,32)CFG(2,2,64)CFG(2,2,128)
  CFG(2,4,32)CFG(2,4,64)CFG(2,4,128)CFG(2,8,32)CFG(2,8,64)CFG(2,8,128)
  #undef CFG
}
static int streamRegs(int S,int W,int K){
  cudaFuncAttributes a{};
  #define RG(s,w,k) if(S==s&&W==w&&K==k) CK(cudaFuncGetAttributes(&a,kStream<s,w,k>));
  RG(0,1,32)RG(0,1,64)RG(0,1,128)RG(0,2,32)RG(0,2,64)RG(0,2,128)
  RG(0,4,32)RG(0,4,64)RG(0,4,128)RG(0,8,32)RG(0,8,64)RG(0,8,128)
  RG(2,1,32)RG(2,1,64)RG(2,1,128)RG(2,2,32)RG(2,2,64)RG(2,2,128)
  RG(2,4,32)RG(2,4,64)RG(2,4,128)RG(2,8,32)RG(2,8,64)RG(2,8,128)
  #undef RG
  return a.numRegs;
}

static void streamActive(int W, std::vector<int>& v){ v.clear(); for(int w=0;w<W;++w) v.push_back(w); }

static Env runStream(int S,int W,int K,int iters,int reps){
  StreamFn fn; int lw; if(!getStream(S,W,K,fn,lw)){ fprintf(stderr,"no stream %d %d %d\n",S,W,K); exit(3); }
  std::vector<int> act; streamActive(W,act);
  const double warp_bytes=(double)iters*K*shBytes(S);
  const double blk_bytes =(double)W*warp_bytes;
  fn<<<NSM,W*32,BALLAST_BYTES>>>(std::max(1,iters/20),g_b->tele,g_b->smid,g_b->sink);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  std::vector<double> emeds, cymeds; Env last{};
  std::vector<Tele> ht((size_t)NSM*MAXW); std::vector<uint32_t> hs(NSM);
  for(int r=0;r<reps;++r){
    fn<<<NSM,W*32,BALLAST_BYTES>>>(iters,g_b->tele,g_b->smid,g_b->sink);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(ht.data(),g_b->tele,ht.size()*sizeof(Tele),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hs.data(),g_b->smid,NSM*4,cudaMemcpyDeviceToHost));
    Env e=envelope(ht,hs,act,blk_bytes,warp_bytes);
    emeds.push_back(e.env_med); cymeds.push_back(e.env_cy_med); last=e;
  }
  std::sort(emeds.begin(),emeds.end());
  double mean=0; for(double x:emeds) mean+=x; mean/=emeds.size();
  double var=0; for(double x:emeds) var+=(x-mean)*(x-mean);
  last.env_med=emeds[emeds.size()/2]; last.env_cy_med=median(cymeds);
  last.cv=100.0*std::sqrt(var/emeds.size())/(mean>0?mean:1);
  return last;
}

static void cfgDiscrimAttr(){
  #define CFGD(s,w,k) CK(cudaFuncSetAttribute(kDiscrim<s,w,k>,cudaFuncAttributeMaxDynamicSharedMemorySize,BALLAST_BYTES));
  CFGD(2,4,64)CFGD(2,4,128)CFGD(2,8,64)
  #undef CFGD
}
static void launchDiscrim(int S,int Wcp,int K,int itcp,int itlds,int cpOn,int ldsOn){
  #define LD(s,w,k) if(S==s&&Wcp==w&&K==k) kDiscrim<s,w,k><<<NSM,16*32,BALLAST_BYTES>>>(itcp,itlds,cpOn,ldsOn,1.5f,g_b->src,g_b->tele,g_b->smid,g_b->sink);
  LD(2,4,64)LD(2,4,128)LD(2,8,64)
  #undef LD
}
static void discrimActive(int Wcp,int cpOn,int ldsOn,std::vector<int>& cpW,std::vector<int>& ldsW){
  cpW.clear(); ldsW.clear();
  if(cpOn) for(int w=0;w<Wcp;++w) cpW.push_back(w);
  if(ldsOn) for(int w=8;w<16;++w) ldsW.push_back(w);
}
struct Drow { double cp_env, lds_env, cp_span, lds_span, mix_span; int cov; uint32_t bad; };
static Drow runDiscrim(int S,int Wcp,int K,int itcp,int itlds,int cpOn,int ldsOn,int reps){
  std::vector<int> cpW,ldsW; discrimActive(Wcp,cpOn,ldsOn,cpW,ldsW);
  const double cp_warp_bytes=(double)itcp*K*shBytes(S);
  const double cp_blk_bytes =(double)Wcp*cp_warp_bytes;
  const double lds_warp_bytes=(double)itlds*512.0;
  const double lds_blk_bytes =(double)8*lds_warp_bytes;
  launchDiscrim(S,Wcp,K,std::max(1,itcp/20),std::max(1,itlds/20),cpOn,ldsOn);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  std::vector<double> cpE,ldsE,cpS,ldsS,mixS; Drow d{}; uint32_t bad=0; int cov=0;
  std::vector<Tele> ht((size_t)NSM*MAXW); std::vector<uint32_t> hs(NSM);
  for(int r=0;r<reps;++r){
    launchDiscrim(S,Wcp,K,itcp,itlds,cpOn,ldsOn);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(ht.data(),g_b->tele,ht.size()*sizeof(Tele),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hs.data(),g_b->smid,NSM*4,cudaMemcpyDeviceToHost));
    { std::vector<uint32_t> u(hs); std::sort(u.begin(),u.end());
      cov=(int)(std::unique(u.begin(),u.end())-u.begin()); }
    std::vector<double> cpr,ldsr,cps,ldss,mxs;
    for(int blk=0;blk<NSM;++blk){
      uint64_t c0=~0ull,c1=0,l0=~0ull,l1=0; int nc=0,nl=0;
      for(int w: cpW){ const Tele& t=ht[(size_t)blk*MAXW+w]; if(t.ok!=1)bad|=2; if(t.t1<=t.t0)continue;
        c0=std::min(c0,t.t0); c1=std::max(c1,t.t1); ++nc; }
      for(int w: ldsW){ const Tele& t=ht[(size_t)blk*MAXW+w]; if(t.ok!=1)bad|=2; if(t.t1<=t.t0)continue;
        l0=std::min(l0,t.t0); l1=std::max(l1,t.t1); ++nl; }
      if(cpOn && nc>0){ cps.push_back((double)(c1-c0)); cpr.push_back(cp_blk_bytes/(double)(c1-c0)); }
      if(ldsOn && nl>0){ ldss.push_back((double)(l1-l0)); ldsr.push_back(lds_blk_bytes/(double)(l1-l0)); }
      uint64_t m0=~0ull,m1=0;
      if(cpOn&&nc>0){ m0=std::min(m0,c0); m1=std::max(m1,c1); }
      if(ldsOn&&nl>0){ m0=std::min(m0,l0); m1=std::max(m1,l1); }
      if(m1>m0) mxs.push_back((double)(m1-m0));
    }
    cpE.push_back(median(cpr)); ldsE.push_back(median(ldsr));
    cpS.push_back(median(cps)); ldsS.push_back(median(ldss)); mixS.push_back(median(mxs));
  }
  d.cp_env=median(cpE); d.lds_env=median(ldsE);
  d.cp_span=median(cpS); d.lds_span=median(ldsS); d.mix_span=median(mixS);
  d.cov=cov; d.bad=bad; return d;
}

static FILE* g_csv=nullptr;
static void csvOpen(const char* p){ bool ex=false; { FILE* t=fopen(p,"r"); if(t){ex=true;fclose(t);} }
  g_csv=fopen(p,"a"); if(!g_csv){ fprintf(stderr,"cannot open %s\n",p); exit(1);}
  if(!ex){ fprintf(g_csv,"kind,shape,W,K,iters,reps,regs,env_med,env_min,env_max,pw_mean,env_cy,cv,covered,bad,gpu,note\n"); fflush(g_csv);} }
static void csvRow(const char* kind,int S,int W,int K,int iters,int reps,int regs,const Env& e,const char* note){
  if(g_csv){ fprintf(g_csv,"%s,%s,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.0f,%.3f,%d,%u,%s,%s\n",
    kind,shName(S),W,K,iters,reps,regs,e.env_med,e.env_min,e.env_max,e.pw_mean,e.env_cy_med,e.cv,e.covered,e.bad,gpu(),note);
    fflush(g_csv); fsync(fileno(g_csv)); } }

int main(int argc,char** argv){
  const char* mode=argc>1?argv[1]:"help";
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p,0));
  fprintf(stderr,"=== cp_throughput (%s) on %s, %d SMs, CUDA_VISIBLE_DEVICES=%s ===\n",mode,p.name,p.multiProcessorCount,gpu());
  if(p.multiProcessorCount!=NSM){ fprintf(stderr,"SM %d != %d\n",p.multiProcessorCount,NSM); return 1; }
  cfgStreamAttr(); cfgDiscrimAttr();
  Buffers b; g_b=&b;
  g_hsrc.resize(4096); for(int i=0;i<4096;++i) g_hsrc[i]=(float)((i*1103515245u+12345u)&0xFFFFu)/65536.0f-0.5f;

  if(!strcmp(mode,"verify")){
    int bad=0;
    for(int S : {0,2}){
      const int W=8;
      uint32_t* dv; CK(cudaMalloc(&dv,(size_t)MAXW*8*32*4));
      CK(cudaMemset(dv,0,(size_t)MAXW*8*32*4));
      if(S==0) kVerify<0,8><<<1,8*32>>>(dv); else kVerify<2,8><<<1,8*32>>>(dv);
      CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
      std::vector<uint32_t> h((size_t)MAXW*8*32); CK(cudaMemcpy(h.data(),dv,h.size()*4,cudaMemcpyDeviceToHost));
      const int BAND=NCOLS/W;
      int cells=0,ok=0;
      for(int w=0;w<W;++w){ uint32_t q=(uint32_t)(w&3);
        for(int c=0;c<8;++c) for(int lane=0;lane<32;++lane){
          uint32_t L=q*32u+(uint32_t)lane;
          uint32_t got=h[((size_t)w*8+c)*32+lane]; uint32_t want;
          if(S==2){ want=exp128((uint32_t)w,L,(uint32_t)c); }
          else { if(L!=0) continue; want=srcw((uint32_t)w,(uint32_t)c); }
          ++cells; if(got==want) ++ok;
          else if(cells-ok<=4) fprintf(stderr,"  MISS %s w%d c%d lane%d L%u got=%08x want=%08x\n",shName(S),w,c,lane,L,got,want);
        }
      }
      printf("VERIFY %-9s W=%d cells=%d ok=%d -> %s\n",shName(S),W,cells,ok,(cells>0&&ok==cells)?"PASS":"FAIL");
      if(ok!=cells) bad=1;
      cudaFree(dv);
    }
    printf(bad?"CP_BW VERIFY FAIL\n":"CP_BW VERIFY PASS (both shapes, bit-exact)\n");
    return bad;
  }

  if(!strcmp(mode,"calibrate")){
    if(argc<6){ fprintf(stderr,"calibrate <shape 0|2> <W> <K> <target_cy>\n"); return 1; }
    int S=atoi(argv[2]),W=atoi(argv[3]),K=atoi(argv[4]); double tgt=atof(argv[5]);
    int it=2000; Env e=runStream(S,W,K,it,3);
    double per=e.env_cy_med/it; if(per<1) per=1;
    int rec=(int)std::min(std::max((long)llround(tgt/per),200L),4000000L);
    printf("CAL shape=%s W=%d K=%d envcy=%.0f per_iter=%.2f env=%.1f B/cy/SM rec_iters=%d cov=%d\n",
      shName(S),W,K,e.env_cy_med,per,e.env_med,rec,e.covered);
    return e.covered==NSM?0:4;
  }

  if(!strcmp(mode,"run")){
    if(argc<8){ fprintf(stderr,"run <csv> <shape> <W> <K> <iters> <reps>\n"); return 1; }
    csvOpen(argv[2]);
    int S=atoi(argv[3]),W=atoi(argv[4]),K=atoi(argv[5]),it=atoi(argv[6]),reps=atoi(argv[7]);
    int regs=streamRegs(S,W,K);
    Env e=runStream(S,W,K,it,reps);
    char note[64]; snprintf(note,64,"cp_sustained_spread");
    csvRow("cp_stream",S,W,K,it,reps,regs,e,note);
    printf("RUN cp_stream %-9s W=%d K=%d it=%d reps=%d regs=%d : env=%.1f [%.1f..%.1f] B/cy/SM pw=%.1f cv=%.1f%% cov=%d bad=%u\n",
      shName(S),W,K,it,reps,regs,e.env_med,e.env_min,e.env_max,e.pw_mean,e.cv,e.covered,e.bad);
    return (e.covered==NSM&&e.bad==0)?0:4;
  }

  if(!strcmp(mode,"count")){
    if(argc<6){ fprintf(stderr,"count <shape> <W> <K> <iters>\n"); return 1; }
    int S=atoi(argv[2]),W=atoi(argv[3]),K=atoi(argv[4]),it=atoi(argv[5]);
    StreamFn fn; int lw; if(!getStream(S,W,K,fn,lw)){ fprintf(stderr,"no stream\n"); return 3; }
    fn<<<NSM,W*32,BALLAST_BYTES>>>(it,g_b->tele,g_b->smid,g_b->sink);
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    printf("COUNT cp_stream %s W=%d K=%d iters=%d expect_utccp=%lld\n",
      shName(S),W,K,it,(long long)NSM*W*it*K);
    return 0;
  }

  if(!strcmp(mode,"discrim")){
    if(argc<8){ fprintf(stderr,"discrim <csv> <shape> <Wcp> <K> <itcp> <itlds> [reps]\n"); return 1; }
    const char* csvp=argv[2];
    int S=atoi(argv[3]),Wcp=atoi(argv[4]),K=atoi(argv[5]),itcp=atoi(argv[6]),itlds=atoi(argv[7]);
    int reps=argc>8?atoi(argv[8]):5;
    Drow solo_cp =runDiscrim(S,Wcp,K,itcp,itlds,1,0,reps);
    Drow solo_lds=runDiscrim(S,Wcp,K,itcp,itlds,0,1,reps);
    Drow mix     =runDiscrim(S,Wcp,K,itcp,itlds,1,1,reps);
    double sum=solo_cp.cp_span+solo_lds.lds_span, mx=std::max(solo_cp.cp_span,solo_lds.lds_span);
    double eta=(sum>mx)?(sum-mix.mix_span)/(sum-mx):0;
    double rho_cp =(solo_cp.cp_env>0)?mix.cp_env/solo_cp.cp_env:0;
    double rho_lds=(solo_lds.lds_env>0)?mix.lds_env/solo_lds.lds_env:0;
    double combined=mix.cp_env+mix.lds_env;
    double coterm = (mix.mix_span>0)? std::min(mix.cp_span,mix.lds_span)/mix.mix_span : 0;
    printf("DISCRIM %s Wcp=%d K=%d itcp=%d itlds=%d reps=%d\n",shName(S),Wcp,K,itcp,itlds,reps);
    printf("  solo:  cp=%.1f B/cy/SM (span %.0f cy)   lds=%.1f B/cy/SM (span %.0f cy)\n",
      solo_cp.cp_env,solo_cp.cp_span,solo_lds.lds_env,solo_lds.lds_span);
    printf("  mix:   cp=%.1f (rho %.3f, span %.0f)   lds=%.1f (rho %.3f, span %.0f)   coterm=%.2f\n",
      mix.cp_env,rho_cp,mix.cp_span,mix.lds_env,rho_lds,mix.lds_span,coterm);
    printf("  mix combined (avg over each role's own span) = %.1f B/cy/SM\n",combined);
    printf("  eta=%.4f  (sum=%.0f max=%.0f mix=%.0f cy)  cov=%d/%d/%d bad=%u/%u/%u\n",
      eta,sum,mx,mix.mix_span,solo_cp.cov,solo_lds.cov,mix.cov,solo_cp.bad,solo_lds.bad,mix.bad);
    printf("  VERDICT: shares smem port = %s\n", (eta<0.35 || combined<160.0)?"YES (serialize)":"NO (own path)");
    FILE* f=fopen(csvp,"a"); if(f){
      long sz; { fseek(f,0,SEEK_END); sz=ftell(f); }
      if(sz==0) fprintf(f,"shape,Wcp,K,itcp,itlds,reps,solo_cp,solo_lds,mix_cp,mix_lds,combined,rho_cp,rho_lds,eta,cov,gpu\n");
      fprintf(f,"%s,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%d,%s\n",
        shName(S),Wcp,K,itcp,itlds,reps,solo_cp.cp_env,solo_lds.lds_env,mix.cp_env,mix.lds_env,combined,
        rho_cp,rho_lds,eta,mix.cov,gpu());
      fflush(f); fsync(fileno(f)); fclose(f);
    }
    return (mix.cov==NSM)?0:4;
  }

  if(!strcmp(mode,"discrim_count")){
    if(argc<8){ fprintf(stderr,"discrim_count <shape> <Wcp> <K> <itcp> <itlds> <cpOn> <ldsOn>\n"); return 1; }
    int S=atoi(argv[2]),Wcp=atoi(argv[3]),K=atoi(argv[4]),itcp=atoi(argv[5]),itlds=atoi(argv[6]);
    int cpOn=atoi(argv[7]),ldsOn=argc>8?atoi(argv[8]):1;
    launchDiscrim(S,Wcp,K,itcp,itlds,cpOn,ldsOn);
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    printf("DISCRIM_COUNT %s Wcp=%d K=%d itcp=%d itlds=%d cpOn=%d ldsOn=%d expect_utccp=%lld expect_shared_ld=%lld\n",
      shName(S),Wcp,K,itcp,itlds,cpOn,ldsOn,
      (long long)(cpOn?(long long)NSM*Wcp*itcp*K:0),(long long)(ldsOn?(long long)NSM*8*itlds:0));
    return 0;
  }

  fprintf(stderr,"usage: verify|calibrate|run|count|discrim|discrim_count ...\n");
  return 1;
}
