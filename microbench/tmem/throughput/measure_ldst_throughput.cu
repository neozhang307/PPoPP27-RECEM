// Sustained tcgen05.ld and tcgen05.st bandwidth against the number of warps per SM and
// the number of operations in flight.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../../common/shape_ops.cuh"

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); \
  exit(1); } } while(0)

#ifdef NSM_OVERRIDE
constexpr int NSM = NSM_OVERRIDE;
#else
constexpr int NSM = 148;
#endif
constexpr int MAXLW = 16;
constexpr int BALLAST_BYTES = 131584;
constexpr int LD_SPAN = 512;

struct Tele { uint64_t t0,t1; uint32_t fold,sterr; };

__device__ __forceinline__ uint32_t smid(){
  uint32_t x; asm volatile("mov.u32 %0, %%smid;" : "=r"(x)); return x;
}
__device__ __forceinline__ uint64_t gtimer(){
  uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}

enum { L0=0, L1, L2, L3, L4, L5, L6, L7, L8, L9, L10, L11, L12, L13, L14,
       L15, L16, L17, L18, L19, L20, L21, L22, NCFG };
template <int CFG> struct Cfg;
#define CFGDEF(ID, NREG_, OPCOLS_, ROWSPLIT_, LDF, STF)                          \
  template <> struct Cfg<ID> {                                                   \
    static constexpr int NREG=NREG_, OPCOLS=OPCOLS_, ROWSPLIT=ROWSPLIT_;         \
    static __device__ __forceinline__ void ld(uint32_t a, uint32_t* v){LDF(a,v);}\
    static __device__ __forceinline__ void st(uint32_t a, const uint32_t* v){STF(a,v);} \
  };
CFGDEF(L0, 16, 16, 0, ld_32x32b_x16,        st_32x32b_x16)
CFGDEF(L1, 32, 32, 0, ld_32x32b_x32,        st_32x32b_x32)
CFGDEF(L2, 16, 32, 1, ld_16x64b_x16,        st_16x64b_x16)
CFGDEF(L3, 16, 32, 1, ld_16x128b_x8,        st_16x128b_x8)
CFGDEF(L4, 16, 32, 1, ld_16x256b_x4,        st_16x256b_x4)
CFGDEF(L5, 16, 16, 1, ld_16x32bx2_x16<128>, st_16x32bx2_x16<128>)
CFGDEF(L6,  1,  1, 0, ld_32x32b_x1,         st_32x32b_x1)
CFGDEF(L7,  2,  2, 0, ld_32x32b_x2,         st_32x32b_x2)
CFGDEF(L8,  4,  4, 0, ld_32x32b_x4,         st_32x32b_x4)
CFGDEF(L9,  8,  8, 0, ld_32x32b_x8,         st_32x32b_x8)
CFGDEF(L10, 8, 16, 1, ld_16x64b_x8,         st_16x64b_x8)
CFGDEF(L11,32, 32, 1, ld_16x32bx2_x32<128>, st_16x32bx2_x32<128>)
CFGDEF(L12, 8,  8, 1, ld_16x32bx2_x8<128>,  st_16x32bx2_x8<128>)
CFGDEF(L13, 4,  4, 1, ld_16x32bx2_x4<128>,  st_16x32bx2_x4<128>)
CFGDEF(L14, 4,  8, 1, ld_16x64b_x4,         st_16x64b_x4)
CFGDEF(L15, 1,  2, 1, ld_16x64b_x1,         st_16x64b_x1)
CFGDEF(L16, 2,  4, 1, ld_16x64b_x2,         st_16x64b_x2)
CFGDEF(L17, 2,  4, 1, ld_16x128b_x1,        st_16x128b_x1)
CFGDEF(L18, 4,  8, 1, ld_16x128b_x2,        st_16x128b_x2)
CFGDEF(L19, 4,  8, 1, ld_16x256b_x1,        st_16x256b_x1)
CFGDEF(L20, 8, 16, 1, ld_16x256b_x2,        st_16x256b_x2)
CFGDEF(L21, 1,  1, 1, ld_16x32bx2_x1<128>,  st_16x32bx2_x1<128>)
CFGDEF(L22, 2,  2, 1, ld_16x32bx2_x2<128>,  st_16x32bx2_x2<128>)

static const char* cfg_name(int c){ static const char* n[]={"32x32b.x16","32x32b.x32",
  "16x64b.x16","16x128b.x8","16x256b.x4","16x32bx2.x16",
  "32x32b.x1","32x32b.x2","32x32b.x4","32x32b.x8","16x64b.x8","16x32bx2.x32",
  "16x32bx2.x8","16x32bx2.x4","16x64b.x4",
  "16x64b.x1","16x64b.x2","16x128b.x1","16x128b.x2","16x256b.x1","16x256b.x2",
  "16x32bx2.x1","16x32bx2.x2"}; return n[c]; }
static int cfg_nreg(int c){ const int v[]={16,32,16,16,16,16, 1,2,4,8, 8,32, 8,4,4,
  1,2,2,4,4,8, 1,2}; return v[c]; }
static int cfg_opcols(int c){ const int v[]={16,32,32,32,32,16, 1,2,4,8, 16,32, 8,4,8,
  2,4,4,8,8,16, 1,2}; return v[c]; }
static int cfg_rowsplit(int c){ const int v[]={0,0,1,1,1,1, 0,0,0,0, 1,1, 1,1,1,
  1,1,1,1,1,1, 1,1}; return v[c]; }
static bool cfg_halfsplit(int c){ return c==L5||c==L11||c==L12||c==L13||c==L21||c==L22; }
static int cfg_off(int c){ return cfg_halfsplit(c)?128:0; }
static int cfg_sassf(int c){ return cfg_halfsplit(c)?2:1; }

enum { STACK=0, SPREAD=1 };
static int place_launch(int place,int nsel){ return place==STACK? 4*(nsel-1)+1 : nsel; }

struct WAddr { bool active; uint32_t qlane, cbase; };
__host__ __device__ __forceinline__ WAddr waddr(int place,int nsel,int rowsplit,int w){
  WAddr r; int q,slot;
  if(place==STACK){ r.active=((w&3)==0)&&((w>>2)<nsel); q=0; slot=w>>2; }
  else            { r.active=(w<nsel);                  q=w&3; slot=w>>2; }
  if(rowsplit){ r.qlane=(uint32_t)(q*32+(slot&1)*16); r.cbase=(uint32_t)((slot>>1)*256); }
  else        { r.qlane=(uint32_t)(q*32);             r.cbase=(uint32_t)(slot*128); }
  return r;
}

__device__ __host__ __forceinline__ uint32_t stsrc(uint32_t addr0,int k){
  return (addr0*2654435761u) ^ (0x85ebca6bu*(uint32_t)(k+1));
}

__device__ __forceinline__ void seed_quadrant(uint32_t base,int warp,int lane){
  const uint32_t la=(uint32_t)((warp&3)*32);
  const uint32_t row=la+(uint32_t)lane;
  #pragma unroll 1
  for(int g=0;g<16;++g){
    uint32_t v[32];
    #pragma unroll
    for(int k=0;k<32;++k) v[k]=pattern(row,(uint32_t)(g*32+k));
    st_32x32b_x32(tm_addr(base,la,(uint32_t)(g*32)), v);
    if((g&3)==3) tm_wait_st();
  }
  tm_wait_st();
}

template <int CFG> struct CfgOff { static constexpr int V = 0; };
template <> struct CfgOff<L5>    { static constexpr int V = 128; };
template <> struct CfgOff<L11>   { static constexpr int V = 128; };
template <> struct CfgOff<L12>   { static constexpr int V = 128; };
template <> struct CfgOff<L13>   { static constexpr int V = 128; };
template <> struct CfgOff<L21>   { static constexpr int V = 128; };
template <> struct CfgOff<L22>   { static constexpr int V = 128; };

static constexpr int pow2_floor(int n){ int p=1; while(p*2<=n) p*=2; return p; }

template <int CFG,int DEPTH,int OP> struct Rot {
  static constexpr int FOOT = DEPTH*Cfg<CFG>::OPCOLS;
  static constexpr int SPAN = (OP==0) ? LD_SPAN
                                      : (Cfg<CFG>::ROWSPLIT ? 256 : 128);
  static constexpr int P    = (SPAN/FOOT > 0) ? SPAN/FOOT : 1;
};

static constexpr int npos_of(int off,int opc){ return pow2_floor((LD_SPAN-off)/opc); }

template <int CFG,int DEPTH,int PLACE,int NSEL> struct RingV3 {
  static constexpr int OPC     = Cfg<CFG>::OPCOLS;
  static constexpr int NPOS    = npos_of(CfgOff<CFG>::V, OPC);
  static_assert(NPOS*OPC + CfgOff<CFG>::V <= LD_SPAN,
                "v3 ld ring over-rotates: access reaches past LD_SPAN");
  static_assert(2*NPOS*OPC + CfgOff<CFG>::V > LD_SPAN,
                "v3 ld ring under-rotates: NPOS is not maximal");
  static constexpr int  MAXSLOT = (PLACE==STACK) ? (NSEL-1) : ((NSEL-1)>>2);
  static constexpr bool ST_HIGH = Cfg<CFG>::ROWSPLIT && (MAXSLOT>>1)>0;
  static constexpr int ST_SPAN = (CfgOff<CFG>::V!=0 && ST_HIGH)
                                 ? CfgOff<CFG>::V
                                 : (Cfg<CFG>::ROWSPLIT ? 256 : 128);
  static constexpr int ST_FOOT = DEPTH*OPC;
  static constexpr int ST_P    = (ST_SPAN/ST_FOOT>0) ? ST_SPAN/ST_FOOT : 1;
};

template <int CFG,int DEPTH,int OP,int PLACE,int NSEL,int LAUNCH>
__global__ void __launch_bounds__(LAUNCH*32,1)
plc_kernel(const __grid_constant__ int iters, Tele* tele,
           uint32_t* sinks, uint32_t* smids){
  extern __shared__ __align__(16) unsigned char dyn[];
  const int tid=(int)threadIdx.x, warp=tid>>5, lane=tid&31;
  if(tid==0) smids[blockIdx.x]=smid();

  uint32_t* sbase=(uint32_t*)dyn;
  if(warp==0){ tm_alloc((uint32_t)__cvta_generic_to_shared(sbase),512); tm_relinquish(); }
  __syncthreads();
  const uint32_t base=sbase[0];
  if(warp<4 && warp<LAUNCH) seed_quadrant(base,warp,lane);
  tm_fence_before(); __syncthreads(); tm_fence_after();

  const WAddr wa=waddr(PLACE,NSEL,Cfg<CFG>::ROWSPLIT,warp);
  constexpr int FOOT=Rot<CFG,DEPTH,OP>::FOOT;
  constexpr int SPAN=Rot<CFG,DEPTH,OP>::SPAN;
  constexpr int P   =Rot<CFG,DEPTH,OP>::P;
  constexpr int NR  =Cfg<CFG>::NREG;

  uint32_t acc=0, sterr=0; uint64_t t0=0,t1=0;
  if(wa.active){
    t0=tm_clock64();
    uint32_t p=0;
    #pragma unroll 1
    for(int it=0; it<iters; ++it){
      const uint32_t col=(OP==0) ? ((wa.cbase + p*FOOT) & (LD_SPAN-1))
                                 :  (wa.cbase + p*FOOT);
      const uint32_t a=tm_addr(base, wa.qlane, col);
      if constexpr(OP==0){
        uint32_t v[DEPTH][NR];
        #pragma unroll
        for(int j=0;j<DEPTH;++j) Cfg<CFG>::ld(a+(uint32_t)(j*Cfg<CFG>::OPCOLS), v[j]);
        tm_wait_ld();
        #pragma unroll
        for(int j=0;j<DEPTH;++j) acc^=v[j][0];
      } else {
        uint32_t s[NR];
        #pragma unroll
        for(int k=0;k<NR;++k) s[k]=stsrc(a,k);
        #pragma unroll
        for(int j=0;j<DEPTH;++j) Cfg<CFG>::st(a+(uint32_t)(j*Cfg<CFG>::OPCOLS), s);
        tm_wait_st();
        acc^=s[0];
      }
      ++p; if(p>=P) p=0;
    }
    t1=tm_clock64();
  }

  if(wa.active && OP==1){
    const int plast=(iters>0)?((iters-1)%P):0;
    const uint32_t col=wa.cbase + (uint32_t)(plast*FOOT);
    const uint32_t a=tm_addr(base, wa.qlane, col);
    uint32_t rb[NR]; Cfg<CFG>::ld(a,rb); tm_wait_ld();
    #pragma unroll
    for(int k=0;k<NR;++k) sterr|=(rb[k]!=stsrc(a,k));
  }

  if(wa.active){
    const size_t wi=(size_t)blockIdx.x*MAXLW+(size_t)warp;
    sinks[wi*32u+(size_t)lane]=acc;
    if(lane==0) tele[wi]={t0,t1,acc,sterr};
  }
  __syncthreads();
  if(warp==0) tm_dealloc(base,512);
}

template <int CFG,int DEPTH,int OP,int PLACE,int NSEL,int LAUNCH,bool FULLRB=false>
__global__ void __launch_bounds__(LAUNCH*32,1)
plc_kernel_v3(const __grid_constant__ int iters, Tele* tele,
              uint32_t* sinks, uint32_t* smids){
  extern __shared__ __align__(16) unsigned char dyn[];
  const int tid=(int)threadIdx.x, warp=tid>>5, lane=tid&31;
  if(tid==0) smids[blockIdx.x]=smid();
  uint32_t* sbase=(uint32_t*)dyn;
  if(warp==0){ tm_alloc((uint32_t)__cvta_generic_to_shared(sbase),512); tm_relinquish(); }
  __syncthreads();
  const uint32_t base=sbase[0];
  if(warp<4 && warp<LAUNCH) seed_quadrant(base,warp,lane);
  tm_fence_before(); __syncthreads(); tm_fence_after();

  const WAddr wa=waddr(PLACE,NSEL,Cfg<CFG>::ROWSPLIT,warp);
  constexpr int NR  =Cfg<CFG>::NREG;
  constexpr int OPC =Cfg<CFG>::OPCOLS;
  using Ring=RingV3<CFG,DEPTH,PLACE,NSEL>;
  constexpr int NPOS   =Ring::NPOS;
  constexpr int ST_SPAN=Ring::ST_SPAN;
  constexpr int ST_FOOT=Ring::ST_FOOT;
  constexpr int ST_P   =Ring::ST_P;
  static_assert((NPOS&(NPOS-1))==0,
                "v3 ld ring masks with issue&(NPOS-1): NPOS must be a power of two");

  uint32_t acc=0, sterr=0; uint64_t t0=0,t1=0;
  if(wa.active){
    if constexpr(OP==0){
      uint32_t v[DEPTH][NR];
      #pragma unroll
      for(int j=0;j<DEPTH;++j)
        Cfg<CFG>::ld(tm_addr(base,wa.qlane,(uint32_t)((j%NPOS)*OPC)), v[j]);
      uint32_t issue=DEPTH;
      t0=tm_clock64();
      #pragma unroll 1
      for(int it=0; it<iters; ++it){
        #pragma unroll
        for(int j=0;j<DEPTH;++j){
          if constexpr(FULLRB) acc=((acc<<1)|(acc>>31))^v[j][0];
          else                 acc ^= v[j][0];
          Cfg<CFG>::ld(tm_addr(base,wa.qlane,(uint32_t)((issue&(NPOS-1))*OPC)), v[j]);
          ++issue;
        }
      }
      t1=tm_clock64();
      #pragma unroll
      for(int j=0;j<DEPTH;++j){
        if constexpr(FULLRB) acc=((acc<<1)|(acc>>31))^v[j][0];
        else                 acc ^= v[j][0];
      }
    } else {
      uint32_t p=0;
      t0=tm_clock64();
      #pragma unroll 1
      for(int it=0; it<iters; ++it){
        const uint32_t a=tm_addr(base, wa.qlane, wa.cbase + p*ST_FOOT);
        uint32_t s[NR];
        #pragma unroll
        for(int k=0;k<NR;++k) s[k]=stsrc(a,k);
        #pragma unroll
        for(int j=0;j<DEPTH;++j) Cfg<CFG>::st(a+(uint32_t)(j*OPC), s);
        acc^=s[0];
        ++p; if(p>=ST_P) p=0;
      }
      t1=tm_clock64();
      tm_wait_st();
    }
  }

  if(wa.active && OP==1){
    if constexpr(FULLRB){
      const int pmax=(iters<ST_P)?iters:ST_P;
      #pragma unroll 1
      for(int p=0;p<pmax;++p){
        const uint32_t a=tm_addr(base, wa.qlane, wa.cbase + (uint32_t)(p*ST_FOOT));
        #pragma unroll 1
        for(int j=0;j<DEPTH;++j){
          uint32_t rb[NR]; Cfg<CFG>::ld(a+(uint32_t)(j*OPC),rb); tm_wait_ld();
          bool cmp=true;
          if constexpr(CfgOff<CFG>::V!=0 && Ring::ST_SPAN>CfgOff<CFG>::V)
            cmp=(lane<16)==(p*ST_FOOT+j*OPC<CfgOff<CFG>::V);
          if(cmp){
            #pragma unroll
            for(int k=0;k<NR;++k) sterr|=(rb[k]!=stsrc(a,k));
          }
        }
      }
      #pragma unroll
      for(int o=16;o>0;o>>=1) sterr|=__shfl_xor_sync(0xffffffffu,sterr,o);
    } else {
      const int plast=(iters>0)?((iters-1)%ST_P):0;
      const uint32_t a=tm_addr(base, wa.qlane, wa.cbase + (uint32_t)(plast*ST_FOOT));
      uint32_t rb[NR]; Cfg<CFG>::ld(a,rb); tm_wait_ld();
      #pragma unroll
      for(int k=0;k<NR;++k) sterr|=(rb[k]!=stsrc(a,k));
    }
  }

  if(wa.active){
    const size_t wi=(size_t)blockIdx.x*MAXLW+(size_t)warp;
    sinks[wi*32u+(size_t)lane]=acc;
    if(lane==0) tele[wi]={t0,t1,acc,sterr};
  }
  __syncthreads();
  if(warp==0) tm_dealloc(base,512);
}

struct DroopSample { uint64_t cyc, tns; };
constexpr int DROOP_MAX = 512;

template <int CFG,int DEPTH,int NSEL,int LAUNCH,int SAMPLE_EVERY>
__global__ void __launch_bounds__(LAUNCH*32,1)
sustained_kernel(const __grid_constant__ long long iters, DroopSample* ring,
                 int* ringcnt, uint32_t* sinks, uint32_t* smids){
  extern __shared__ __align__(16) unsigned char dyn[];
  const int tid=(int)threadIdx.x, warp=tid>>5, lane=tid&31;
  if(tid==0) smids[blockIdx.x]=smid();
  uint32_t* sbase=(uint32_t*)dyn;
  if(warp==0){ tm_alloc((uint32_t)__cvta_generic_to_shared(sbase),512); tm_relinquish(); }
  __syncthreads();
  const uint32_t base=sbase[0];
  if(warp<4 && warp<LAUNCH) seed_quadrant(base,warp,lane);
  tm_fence_before(); __syncthreads(); tm_fence_after();

  const WAddr wa=waddr(SPREAD,NSEL,Cfg<CFG>::ROWSPLIT,warp);
  constexpr int FOOT=DEPTH*Cfg<CFG>::OPCOLS;
  constexpr int P=(LD_SPAN/FOOT>0)?LD_SPAN/FOOT:1;
  constexpr int NR=Cfg<CFG>::NREG;
  const bool sampler=(warp==0 && lane==0);
  DroopSample* myring=ring+(size_t)blockIdx.x*DROOP_MAX;
  int scnt=0;

  uint32_t acc=0;
  if(wa.active){
    uint32_t p=0; long long nextsample=0;
    #pragma unroll 1
    for(long long it=0; it<iters; ++it){
      const uint32_t col=(wa.cbase + p*FOOT) & (LD_SPAN-1);
      const uint32_t a=tm_addr(base, wa.qlane, col);
      uint32_t v[DEPTH][NR];
      #pragma unroll
      for(int j=0;j<DEPTH;++j) Cfg<CFG>::ld(a+(uint32_t)(j*Cfg<CFG>::OPCOLS), v[j]);
      tm_wait_ld();
      #pragma unroll
      for(int j=0;j<DEPTH;++j) acc^=v[j][0];
      ++p; if(p>=P) p=0;
      if(sampler && it>=nextsample && scnt<DROOP_MAX){
        myring[scnt].cyc=tm_clock64();
        myring[scnt].tns=gtimer();
        ++scnt; nextsample += SAMPLE_EVERY;
      }
    }
  }
  if(sampler) ringcnt[blockIdx.x]=scnt;
  if(wa.active){
    const size_t wi=(size_t)blockIdx.x*MAXLW+(size_t)warp;
    sinks[wi*32u+(size_t)lane]=acc;
  }
  __syncthreads();
  if(warp==0) tm_dealloc(base,512);
}

struct Buffers {
  Tele* tele=nullptr; uint32_t *sink=nullptr,*smid=nullptr;
  DroopSample* ring=nullptr; int* ringcnt=nullptr;
  Buffers(){
    CK(cudaMalloc(&tele,(size_t)NSM*MAXLW*sizeof(Tele)));
    CK(cudaMalloc(&sink,(size_t)NSM*MAXLW*32*sizeof(uint32_t)));
    CK(cudaMalloc(&smid,(size_t)NSM*sizeof(uint32_t)));
    CK(cudaMalloc(&ring,(size_t)NSM*DROOP_MAX*sizeof(DroopSample)));
    CK(cudaMalloc(&ringcnt,(size_t)NSM*sizeof(int)));
  }
};

static double median(std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; }

static uint32_t map_reg0_lb(int cfg,uint32_t LB,int l,uint32_t c0,int off){
  switch(cfg){
    case L0: case L1: case L6: case L7: case L8: case L9:
      return pattern(LB+(uint32_t)l, c0);
    case L2: case L10: case L14: case L15: case L16:
      return pattern(LB+(uint32_t)((l>>2)+8*(l&1)), c0+(uint32_t)((l>>1)&1));
    case L3: case L17: case L18:
      return pattern(LB+(uint32_t)(l>>2), c0+(uint32_t)(l&3));
    case L4: case L19: case L20:
      return pattern(LB+(uint32_t)(l>>2), c0+(uint32_t)(2*(l&3)));
    case L5: case L11: case L12: case L13: case L21: case L22:
      return l<16? pattern(LB+(uint32_t)l, c0)
                 : pattern(LB+(uint32_t)(l-16), c0+(uint32_t)off);
  }
  return 0;
}
static uint32_t expected_ld(int cfg,int d,int place,int nsel,int w,int l,int iters){
  WAddr wa=waddr(place,nsel,cfg_rowsplit(cfg),w);
  const int foot=d*cfg_opcols(cfg);
  const int P=(LD_SPAN/foot>0)?LD_SPAN/foot:1;
  uint32_t joined=0;
  for(int it=0;it<iters;++it){
    int p=it%P;
    uint32_t colbase=(wa.cbase + (uint32_t)(p*foot)) & (LD_SPAN-1);
    for(int j=0;j<d;++j)
      joined^=map_reg0_lb(cfg,wa.qlane,l,colbase+(uint32_t)(j*cfg_opcols(cfg)),cfg_off(cfg));
  }
  return joined;
}

static uint32_t expected_ld_v3(int cfg,int d,int place,int nsel,int w,int l,int iters,
                               bool seq){
  WAddr wa=waddr(place,nsel,cfg_rowsplit(cfg),w);
  const int opc=cfg_opcols(cfg);
  const int NPOS=npos_of(cfg_off(cfg),opc);
  uint32_t joined=0;
  const long long mend=(long long)(iters+1)*d;
  for(long long m=0;m<mend;++m){
    uint32_t x=map_reg0_lb(cfg,wa.qlane,l,(uint32_t)((m%NPOS)*opc),cfg_off(cfg));
    if(seq) joined=((joined<<1)|(joined>>31))^x; else joined^=x;
  }
  return joined;
}

static long long ncu_body(int cfg,int d,int nsel,int iters){
  return (long long)NSM*nsel*iters*d*cfg_sassf(cfg);
}

struct EnvResult {
  double env_med=0, env_min=0, env_max=0;
  double pw_mean=0, pw_from_sm=0;
  double env_cy_med=0;
  double wall_ms=0, cv=0;
  int covered=0; uint32_t sterr=0;
};

template <int CFG,int DEPTH,int OP,int PLACE,int NSEL,int LAUNCH,bool V3=false,bool FULLRB=false>
static void t_configure(){
  if constexpr(V3)
    CK(cudaFuncSetAttribute(plc_kernel_v3<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH,FULLRB>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,BALLAST_BYTES));
  else
    CK(cudaFuncSetAttribute(plc_kernel<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,BALLAST_BYTES));
}
template <int CFG,int DEPTH,int OP,int PLACE,int NSEL,int LAUNCH,bool V3=false>
static int t_regs(){ cudaFuncAttributes a{};
  if constexpr(V3) CK(cudaFuncGetAttributes(&a,plc_kernel_v3<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH>));
  else             CK(cudaFuncGetAttributes(&a,plc_kernel<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH>));
  return a.numRegs; }
template <int CFG,int DEPTH,int OP,int PLACE,int NSEL,int LAUNCH,bool V3=false,bool FULLRB=false>
static void t_launch(int iters,Buffers& b){
  if constexpr(V3)
    plc_kernel_v3<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH,FULLRB><<<NSM,LAUNCH*32,BALLAST_BYTES>>>(
       iters,b.tele,b.sink,b.smid);
  else
    plc_kernel<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH><<<NSM,LAUNCH*32,BALLAST_BYTES>>>(
       iters,b.tele,b.sink,b.smid);
}

template <int CFG,int DEPTH,int OP,int PLACE,int NSEL,int LAUNCH,bool V3=false>
static EnvResult run_one(int iters,int reps,Buffers& b,int* regs){
  *regs=t_regs<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH,V3>();
  t_launch<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH,V3>(std::max(1,iters/50),b);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  cudaEvent_t a,z; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&z));
  std::vector<Tele> ht((size_t)NSM*MAXLW);
  const double blk_bytes=(double)NSEL*iters*DEPTH*Cfg<CFG>::NREG*128.0;
  const double warp_bytes=(double)iters*DEPTH*Cfg<CFG>::NREG*128.0;
  std::vector<double> env_med_reps, wall_reps; std::vector<double> all_env, all_pw;
  std::vector<double> env_cy_reps;
  uint32_t sterr=0; int covered=0;
  for(int rep=0;rep<reps;++rep){
    CK(cudaEventRecord(a)); t_launch<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH,V3>(iters,b);
    CK(cudaEventRecord(z)); CK(cudaEventSynchronize(z)); CK(cudaGetLastError());
    float ms=0; CK(cudaEventElapsedTime(&ms,a,z)); wall_reps.push_back(ms);
    CK(cudaMemcpy(ht.data(),b.tele,ht.size()*sizeof(Tele),cudaMemcpyDeviceToHost));
    std::vector<uint32_t> hs(NSM);
    CK(cudaMemcpy(hs.data(),b.smid,NSM*4,cudaMemcpyDeviceToHost));
    { std::vector<uint32_t> u(hs); std::sort(u.begin(),u.end());
      covered=(int)(std::unique(u.begin(),u.end())-u.begin()); }
    std::vector<double> env_sm, env_cy;
    for(int blk=0;blk<NSM;++blk){
      uint64_t mint0=~0ull,maxt1=0; int nact=0;
      for(int w=0;w<LAUNCH;++w){
        WAddr wa=waddr(PLACE,NSEL,Cfg<CFG>::ROWSPLIT,w); if(!wa.active) continue;
        const Tele& t=ht[(size_t)blk*MAXLW+w];
        if(t.t0<mint0) mint0=t.t0; if(t.t1>maxt1) maxt1=t.t1;
        sterr|=t.sterr; ++nact;
        double win=(double)(t.t1-t.t0);
        if(win>0){ all_pw.push_back(warp_bytes/win); }
      }
      if(nact==0||maxt1<=mint0) continue;
      double envcy=(double)(maxt1-mint0);
      double rate=blk_bytes/envcy;
      env_sm.push_back(rate); env_cy.push_back(envcy);
      all_env.push_back(rate);
    }
    env_med_reps.push_back(median(env_sm));
    env_cy_reps.push_back(median(env_cy));
  }
  EnvResult r; r.covered=covered; r.sterr=sterr;
  r.env_med=median(env_med_reps);
  r.env_cy_med=median(env_cy_reps);
  r.wall_ms=median(wall_reps);
  std::sort(all_env.begin(),all_env.end());
  r.env_min=all_env.front(); r.env_max=all_env.back();
  double m=0; for(double x:all_pw) m+=x; r.pw_mean=all_pw.empty()?0:m/all_pw.size();
  r.pw_from_sm=r.pw_mean*NSEL;
  double mean=0; for(double x:env_med_reps) mean+=x; mean/=env_med_reps.size();
  double var=0; for(double x:env_med_reps) var+=(x-mean)*(x-mean);
  r.cv=100.0*std::sqrt(var/env_med_reps.size())/(mean>0?mean:1);
  cudaEventDestroy(a); cudaEventDestroy(z); return r;
}

template <int CFG,int DEPTH,int OP,int PLACE,int NSEL,int LAUNCH,bool V3=false>
static bool verify_one(Buffers& b){
  constexpr int iters = !V3 ? 8
      : (OP==0 ? RingV3<CFG,DEPTH,PLACE,NSEL>::NPOS/DEPTH + 2
               : RingV3<CFG,DEPTH,PLACE,NSEL>::ST_P);
  t_launch<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH,V3,(V3 && OP==1)>(iters,b);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  const char* tg=V3?"v3":"v2";
  if(OP==1){
    std::vector<Tele> ht((size_t)NSM*MAXLW);
    CK(cudaMemcpy(ht.data(),b.tele,ht.size()*sizeof(Tele),cudaMemcpyDeviceToHost));
    uint32_t bad=0;
    for(int blk=0;blk<NSM;++blk) for(int w=0;w<LAUNCH;++w){
      WAddr wa=waddr(PLACE,NSEL,Cfg<CFG>::ROWSPLIT,w); if(!wa.active) continue;
      bad|=ht[(size_t)blk*MAXLW+w].sterr;
    }
    printf("VERIFY,%s,st,%s,d%d,place%d,n%d,%s\n",tg,cfg_name(CFG),DEPTH,PLACE,NSEL,bad?"FAIL":"PASS");
    return bad==0;
  }
  int bad=0;
  for(int pass=0; pass<(V3?2:1); ++pass){
    if(pass==1){
      t_launch<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH,V3,V3>(iters,b);
      CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    }
    std::vector<uint32_t> hs((size_t)NSM*MAXLW*32);
    CK(cudaMemcpy(hs.data(),b.sink,hs.size()*4,cudaMemcpyDeviceToHost));
    for(int blk=0;blk<NSM;++blk) for(int w=0;w<LAUNCH;++w){
      WAddr wa=waddr(PLACE,NSEL,Cfg<CFG>::ROWSPLIT,w); if(!wa.active) continue;
      for(int l=0;l<32;++l){
        size_t i=((size_t)blk*MAXLW+w)*32u+(size_t)l;
        uint32_t want=V3?expected_ld_v3(CFG,DEPTH,PLACE,NSEL,w,l,iters,pass==1)
                        :expected_ld   (CFG,DEPTH,PLACE,NSEL,w,l,iters);
        if(hs[i]!=want){ if(bad<4) fprintf(stderr,
          "verify %s %s d%d place%d n%d blk%d w%d l%d pass%d got=%08x want=%08x\n",
          tg,cfg_name(CFG),DEPTH,PLACE,NSEL,blk,w,l,pass,hs[i],want); ++bad; }
      }
    }
  }
  printf("VERIFY,%s,ld,%s,d%d,place%d,n%d,%s,bad=%d\n",tg,cfg_name(CFG),DEPTH,PLACE,NSEL,bad?"FAIL":"PASS",bad);
  return bad==0;
}

template <int CFG,int DEPTH,int OP,int PLACE,int NSEL,int LAUNCH,bool V3=false>
static void ncu_one(int iters,Buffers& b){
  t_launch<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH,V3>(iters,b);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  printf("NCU_ONE,%s,%d,%d,%d,%d,%d,%d,body=%lld\n",
         cfg_name(CFG),CFG,DEPTH,NSEL,OP,PLACE,iters,ncu_body(CFG,DEPTH,NSEL,iters));
}

template <int CFG,int DEPTH,int NSEL,int LAUNCH,int SAMPLE_EVERY>
static void sustained_run(long long iters,Buffers& b,const char* tag,const char* clk){
  cudaFuncSetAttribute(sustained_kernel<CFG,DEPTH,NSEL,LAUNCH,SAMPLE_EVERY>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,BALLAST_BYTES);
  CK(cudaMemset(b.ringcnt,0,NSM*sizeof(int)));
  cudaEvent_t a,z; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&z));
  CK(cudaEventRecord(a));
  sustained_kernel<CFG,DEPTH,NSEL,LAUNCH,SAMPLE_EVERY><<<NSM,LAUNCH*32,BALLAST_BYTES>>>(
     iters,b.ring,b.ringcnt,b.sink,b.smid);
  CK(cudaEventRecord(z)); CK(cudaEventSynchronize(z)); CK(cudaGetLastError());
  float ms=0; CK(cudaEventElapsedTime(&ms,a,z));
  std::vector<DroopSample> hr((size_t)NSM*DROOP_MAX);
  std::vector<int> hc(NSM);
  CK(cudaMemcpy(hr.data(),b.ring,hr.size()*sizeof(DroopSample),cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hc.data(),b.ringcnt,NSM*sizeof(int),cudaMemcpyDeviceToHost));
  const int repSM[]={0,37,74,111,147};
  printf("SUSTAINED_HDR,tag=%s,cfg=%s,d%d,nsel%d,iters=%lld,wall_ms=%.3f,clk=%s\n",
         tag,cfg_name(CFG),DEPTH,NSEL,iters,ms,clk?clk:"NA");
  for(int ri=0;ri<5;++ri){
    int blk=repSM[ri]; int n=hc[blk]; if(n<2) continue;
    DroopSample* r=&hr[(size_t)blk*DROOP_MAX];
    uint64_t c0=r[0].cyc, n0=r[0].tns;
    for(int i=1;i<n;++i){
      double dcy=(double)(r[i].cyc-r[i-1].cyc);
      double dns=(double)(r[i].tns-r[i-1].tns);
      double mhz=(dns>0)?dcy/dns*1e3:0.0;
      double t_ms=(double)(r[i].tns-n0)/1e6;
      printf("SUSTAINED_PT,%s,blk%d,%.4f,%.2f\n",tag,blk,t_ms,mhz);
    }
    (void)c0;
  }
  std::vector<double> late;
  for(int ri=0;ri<5;++ri){
    int blk=repSM[ri]; int n=hc[blk];
    DroopSample* r=&hr[(size_t)blk*DROOP_MAX];
    for(int i=std::max(1,n/2);i<n;++i){
      double dcy=(double)(r[i].cyc-r[i-1].cyc), dns=(double)(r[i].tns-r[i-1].tns);
      if(dns>0) late.push_back(dcy/dns*1e3);
    }
  }
  std::vector<double> early;
  for(int ri=0;ri<5;++ri){ int blk=repSM[ri]; int n=hc[blk];
    DroopSample* r=&hr[(size_t)blk*DROOP_MAX];
    for(int i=1;i<std::max(2,n/8);++i){ double dns=(double)(r[i].tns-r[i-1].tns);
      if(dns>0) early.push_back((double)(r[i].cyc-r[i-1].cyc)/dns*1e3);} }
  double set_mhz=late.empty()?0:median(late);
  double early_mhz=early.empty()?0:median(early);
  int n0c=hc[0]; double avg_mhz=0;
  if(n0c>=2){ DroopSample* r=&hr[0];
    double dcy=(double)(r[n0c-1].cyc-r[0].cyc), dns=(double)(r[n0c-1].tns-r[0].tns);
    avg_mhz=(dns>0)?dcy/dns*1e3:0; }
  printf("SUSTAINED_SUMMARY,%s,wall_ms=%.3f,early_mhz=%.2f,settled_mhz=%.2f,avg_mhz=%.2f,samples_blk0=%d\n",
         tag,ms,early_mhz,set_mhz,avg_mhz,n0c);
  cudaEventDestroy(a); cudaEventDestroy(z);
}

enum { C_CONFIG, C_VERIFY, C_RUN, C_NCU, C_CAL };
static int g_cfg,g_d,g_nsel,g_op,g_place,g_launch,g_iters,g_reps,g_cmd;
static Buffers* g_b; static EnvResult g_res; static int g_regs; static bool g_found,g_ok,g_pruned;
static const char* g_clk=nullptr;

static bool g_v3=false;
static bool g_num=false;
#define BUDGET(LW) ( (65536/((LW)*32)>255?255:65536/((LW)*32)) - 48 )
#define FITS(NREG,DEPTH,LW) ( (NREG)*(DEPTH) <= BUDGET(LW) )

template <int CFG,int DEPTH,int OP,int PLACE,int NSEL,int LAUNCH,bool V3>
static void emit(){
  if constexpr(FITS(Cfg<CFG>::NREG,DEPTH,LAUNCH)){
    if constexpr(V3){
      if(g_cmd==C_CONFIG){
        t_configure<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH,true>();
        t_configure<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH,true,true>();
        return; }
      if(g_cfg==CFG&&g_d==DEPTH&&g_op==OP&&g_place==PLACE&&g_nsel==NSEL){
        g_found=true;
        switch(g_cmd){
          case C_RUN: g_res=run_one<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH,true>(g_iters,g_reps,*g_b,&g_regs); break;
          case C_CAL: g_res=run_one<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH,true>(g_iters,3,*g_b,&g_regs); break;
          case C_VERIFY: g_ok=verify_one<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH,true>(*g_b); break;
          case C_NCU: ncu_one<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH,true>(g_iters,*g_b); break;
        }
      }
    } else {
      if(g_cmd==C_CONFIG){ t_configure<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH>(); return; }
      if(g_cfg==CFG&&g_d==DEPTH&&g_op==OP&&g_place==PLACE&&g_nsel==NSEL){
        g_found=true;
        switch(g_cmd){
          case C_RUN: g_res=run_one<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH>(g_iters,g_reps,*g_b,&g_regs); break;
          case C_CAL: g_res=run_one<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH>(g_iters,3,*g_b,&g_regs); break;
          case C_VERIFY: g_ok=verify_one<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH>(*g_b); break;
          case C_NCU: ncu_one<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH>(g_iters,*g_b); break;
        }
      }
    }
  } else {
    if(g_cmd!=C_CONFIG && g_cfg==CFG&&g_d==DEPTH&&g_op==OP&&g_place==PLACE&&g_nsel==NSEL)
      g_pruned=true;
  }
}
#define VISIT_V2(E) \
  E(L1,2,0,SPREAD,16,16) \
  E(L0,4,0,SPREAD,16,16) \
  E(L2,1,0,SPREAD,16,16) \
  E(L1,4,0,SPREAD,8,8)   \
  E(L1,2,0,STACK,4,13)   \
  E(L3,4,1,SPREAD,16,16)
#define V3_OP(E,CFG,D,P,N,LW) E(CFG,D,0,P,N,LW) E(CFG,D,1,P,N,LW)
#define V3_CD(E,P,N,LW) \
  V3_OP(E,L0,1,P,N,LW) V3_OP(E,L0,2,P,N,LW) V3_OP(E,L0,4,P,N,LW) V3_OP(E,L0,6,P,N,LW) V3_OP(E,L0,8,P,N,LW) \
  V3_OP(E,L1,1,P,N,LW) V3_OP(E,L1,2,P,N,LW) V3_OP(E,L1,4,P,N,LW) V3_OP(E,L1,6,P,N,LW) V3_OP(E,L1,8,P,N,LW) \
  V3_OP(E,L2,1,P,N,LW) V3_OP(E,L2,2,P,N,LW) V3_OP(E,L2,4,P,N,LW) V3_OP(E,L2,6,P,N,LW) V3_OP(E,L2,8,P,N,LW) \
  V3_OP(E,L3,1,P,N,LW) V3_OP(E,L3,2,P,N,LW) V3_OP(E,L3,4,P,N,LW) V3_OP(E,L3,6,P,N,LW) V3_OP(E,L3,8,P,N,LW) \
  V3_OP(E,L4,1,P,N,LW) V3_OP(E,L4,2,P,N,LW) V3_OP(E,L4,4,P,N,LW) V3_OP(E,L4,6,P,N,LW) V3_OP(E,L4,8,P,N,LW) \
  V3_OP(E,L5,1,P,N,LW) V3_OP(E,L5,2,P,N,LW) V3_OP(E,L5,4,P,N,LW) V3_OP(E,L5,6,P,N,LW) V3_OP(E,L5,8,P,N,LW) \
  V3_OP(E,L6,1,P,N,LW)  V3_OP(E,L6,2,P,N,LW)  V3_OP(E,L6,4,P,N,LW)  V3_OP(E,L6,6,P,N,LW)  V3_OP(E,L6,8,P,N,LW)  \
  V3_OP(E,L7,1,P,N,LW)  V3_OP(E,L7,2,P,N,LW)  V3_OP(E,L7,4,P,N,LW)  V3_OP(E,L7,6,P,N,LW)  V3_OP(E,L7,8,P,N,LW)  \
  V3_OP(E,L8,1,P,N,LW)  V3_OP(E,L8,2,P,N,LW)  V3_OP(E,L8,4,P,N,LW)  V3_OP(E,L8,6,P,N,LW)  V3_OP(E,L8,8,P,N,LW)  \
  V3_OP(E,L9,1,P,N,LW)  V3_OP(E,L9,2,P,N,LW)  V3_OP(E,L9,4,P,N,LW)  V3_OP(E,L9,6,P,N,LW)  V3_OP(E,L9,8,P,N,LW)  \
  V3_OP(E,L10,1,P,N,LW) V3_OP(E,L10,2,P,N,LW) V3_OP(E,L10,4,P,N,LW) V3_OP(E,L10,6,P,N,LW) V3_OP(E,L10,8,P,N,LW) \
  V3_OP(E,L11,1,P,N,LW) V3_OP(E,L11,2,P,N,LW) V3_OP(E,L11,4,P,N,LW) V3_OP(E,L11,6,P,N,LW) V3_OP(E,L11,8,P,N,LW) \
  V3_OP(E,L12,1,P,N,LW) V3_OP(E,L12,2,P,N,LW) V3_OP(E,L12,4,P,N,LW) V3_OP(E,L12,6,P,N,LW) V3_OP(E,L12,8,P,N,LW) \
  V3_OP(E,L13,1,P,N,LW) V3_OP(E,L13,2,P,N,LW) V3_OP(E,L13,4,P,N,LW) V3_OP(E,L13,6,P,N,LW) V3_OP(E,L13,8,P,N,LW) \
  V3_OP(E,L14,1,P,N,LW) V3_OP(E,L14,2,P,N,LW) V3_OP(E,L14,4,P,N,LW) V3_OP(E,L14,6,P,N,LW) V3_OP(E,L14,8,P,N,LW) \
  V3_OP(E,L15,1,P,N,LW) V3_OP(E,L15,2,P,N,LW) V3_OP(E,L15,4,P,N,LW) V3_OP(E,L15,6,P,N,LW) V3_OP(E,L15,8,P,N,LW) \
  V3_OP(E,L16,1,P,N,LW) V3_OP(E,L16,2,P,N,LW) V3_OP(E,L16,4,P,N,LW) V3_OP(E,L16,6,P,N,LW) V3_OP(E,L16,8,P,N,LW) \
  V3_OP(E,L17,1,P,N,LW) V3_OP(E,L17,2,P,N,LW) V3_OP(E,L17,4,P,N,LW) V3_OP(E,L17,6,P,N,LW) V3_OP(E,L17,8,P,N,LW) \
  V3_OP(E,L18,1,P,N,LW) V3_OP(E,L18,2,P,N,LW) V3_OP(E,L18,4,P,N,LW) V3_OP(E,L18,6,P,N,LW) V3_OP(E,L18,8,P,N,LW) \
  V3_OP(E,L19,1,P,N,LW) V3_OP(E,L19,2,P,N,LW) V3_OP(E,L19,4,P,N,LW) V3_OP(E,L19,6,P,N,LW) V3_OP(E,L19,8,P,N,LW) \
  V3_OP(E,L20,1,P,N,LW) V3_OP(E,L20,2,P,N,LW) V3_OP(E,L20,4,P,N,LW) V3_OP(E,L20,6,P,N,LW) V3_OP(E,L20,8,P,N,LW) \
  V3_OP(E,L21,1,P,N,LW) V3_OP(E,L21,2,P,N,LW) V3_OP(E,L21,4,P,N,LW) V3_OP(E,L21,6,P,N,LW) V3_OP(E,L21,8,P,N,LW) \
  V3_OP(E,L22,1,P,N,LW) V3_OP(E,L22,2,P,N,LW) V3_OP(E,L22,4,P,N,LW) V3_OP(E,L22,6,P,N,LW) V3_OP(E,L22,8,P,N,LW)
#define VISIT_V3(E) \
  V3_CD(E,STACK,1,1)  V3_CD(E,STACK,2,5)  V3_CD(E,STACK,3,9)  V3_CD(E,STACK,4,13) \
  V3_CD(E,SPREAD,4,4) V3_CD(E,SPREAD,8,8) V3_CD(E,SPREAD,16,16) \
  V3_CD(E,SPREAD,6,6) V3_CD(E,SPREAD,10,10) V3_CD(E,SPREAD,12,12)
#define NUM_OP(E,CFG,D)  E(CFG,D,0,SPREAD,8,8)   E(CFG,D,1,SPREAD,8,8)   \
                         E(CFG,D,0,STACK,1,1)    E(CFG,D,1,STACK,1,1)    \
                         E(CFG,D,0,SPREAD,4,4)   E(CFG,D,1,SPREAD,4,4)   \
                         E(CFG,D,0,SPREAD,16,16) E(CFG,D,1,SPREAD,16,16)
#define NUM_CFG(E,CFG) \
  NUM_OP(E,CFG,1)  NUM_OP(E,CFG,2)  NUM_OP(E,CFG,4)  NUM_OP(E,CFG,6) \
  NUM_OP(E,CFG,8)  NUM_OP(E,CFG,12) NUM_OP(E,CFG,16) NUM_OP(E,CFG,24) NUM_OP(E,CFG,32) \
  NUM_OP(E,CFG,48) NUM_OP(E,CFG,64) NUM_OP(E,CFG,96) NUM_OP(E,CFG,128) \
  NUM_OP(E,CFG,192)
#define VISIT_NUM(E) \
  NUM_CFG(E,L6) NUM_CFG(E,L7) NUM_CFG(E,L8) NUM_CFG(E,L9) NUM_CFG(E,L0) NUM_CFG(E,L1) \
  NUM_CFG(E,L2) NUM_CFG(E,L3) NUM_CFG(E,L4) NUM_CFG(E,L5) NUM_CFG(E,L10) NUM_CFG(E,L11) \
  NUM_CFG(E,L12) NUM_CFG(E,L13) NUM_CFG(E,L14) \
  NUM_CFG(E,L15) NUM_CFG(E,L16) NUM_CFG(E,L17) NUM_CFG(E,L18) NUM_CFG(E,L19) \
  NUM_CFG(E,L20) NUM_CFG(E,L21) NUM_CFG(E,L22)
#define EMIT_CALL(CFG,DEPTH,OP,PLACE,NSEL,LAUNCH) emit<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH,false>();
#define EMIT_CALL_V3(CFG,DEPTH,OP,PLACE,NSEL,LAUNCH) emit<CFG,DEPTH,OP,PLACE,NSEL,LAUNCH,true>();
static void configure_all(){ g_cmd=C_CONFIG;
  g_v3=false; VISIT_V2(EMIT_CALL)
  g_v3=true;  VISIT_V3(EMIT_CALL_V3)
  g_v3=true;  VISIT_NUM(EMIT_CALL_V3) }
static void dispatch(){ g_found=false; g_pruned=false;
  if(g_num){ VISIT_NUM(EMIT_CALL_V3); return; }
  if(g_v3){ VISIT_V3(EMIT_CALL_V3) } else { VISIT_V2(EMIT_CALL) } }

static void parse5(char** a){ g_cfg=atoi(a[2]); g_d=atoi(a[3]); g_op=atoi(a[4]);
  g_place=atoi(a[5]); g_nsel=atoi(a[6]); g_launch=atoi(a[7]); }

int main(int argc,char** argv){
  configure_all(); Buffers b; g_b=&b;
  if(argc<2){ fprintf(stderr,
    "usage: verify|calibrate|ncu_one|run|sustained ...\n"); return 2; }

  g_v3 = (strstr(argv[1],"v3")!=nullptr);
  g_num = (strstr(argv[1],"num")!=nullptr);
  if(g_num) g_v3=true;
  if(!strcmp(argv[1],"verify")||!strcmp(argv[1],"verifyv3")||!strcmp(argv[1],"verifynum")){
    parse5(argv); g_cmd=C_VERIFY; dispatch();
    if(!g_found){ printf("VERIFY,ABSENT,%s\n",
                         g_pruned?"register-capacity":"not-instantiated"); return 7; }
    return g_ok?0:1;
  }
  if(!strcmp(argv[1],"calibrate")||!strcmp(argv[1],"calibratev3")||!strcmp(argv[1],"calibratenum")){
    parse5(argv); g_iters=atoi(argv[8]); g_cmd=C_CAL; dispatch();
    if(!g_found){ printf("CAL,ABSENT\n"); return 7; }
    int rec=(int)llround((double)g_iters*6.0e7/std::max(1.0,g_res.env_cy_med));
    printf("CAL,%s,d%d,op%d,place%d,n%d,envcy=%.0f,env=%.1f,rec=%d,covered=%d\n",
      cfg_name(g_cfg),g_d,g_op,g_place,g_nsel,g_res.env_cy_med,g_res.env_med,rec,g_res.covered);
    return g_res.covered==NSM?0:4;
  }
  if(!strcmp(argv[1],"ncu_one")||!strcmp(argv[1],"ncu_onev3")||!strcmp(argv[1],"ncu_onenum")){
    parse5(argv); g_iters=atoi(argv[8]); g_cmd=C_NCU; dispatch();
    if(!g_found){ printf("NCU_ONE,ABSENT\n"); return 7; } return 0;
  }
  if(!strcmp(argv[1],"run")||!strcmp(argv[1],"runv3")||!strcmp(argv[1],"runnum")){
    parse5(argv); g_iters=atoi(argv[8]); g_reps=atoi(argv[9]);
    double clk=(argc>10)?atof(argv[10]):0.0;
    g_cmd=C_RUN; dispatch();
    if(!g_found){ printf("RUN,ABSENT\n"); return 7; }
    const long long bytes_per_op=(long long)cfg_nreg(g_cfg)*128;
    const long long outst=bytes_per_op*g_d;
    double wall_s=g_res.wall_ms/1e3;
    double blk_bytes=(double)g_nsel*g_iters*g_d*cfg_nreg(g_cfg)*128.0;
    double gpu_bytes=blk_bytes*NSM;
    double gbs_wall=gpu_bytes/wall_s/1e9;
    double implied_mhz=(wall_s>0)?g_res.env_cy_med/wall_s/1e6:0;
    double gbs_at_clk=(clk>0)?g_res.env_med*NSM*clk*1e6/1e9:0;
    printf("RUN,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.0f,%.4f,%.3f,%.3f,%.2f,%.1f,%lld,%lld,%.3f,%d,%u\n",
      cfg_name(g_cfg),g_cfg,g_d,g_op,g_place,g_nsel,g_launch,g_regs,g_iters,g_reps,
      g_res.env_med,g_res.env_min,g_res.env_max,g_res.pw_mean,g_res.pw_from_sm,
      g_res.env_cy_med,g_res.wall_ms,gbs_wall,gbs_at_clk,implied_mhz,clk,
      bytes_per_op,outst,g_res.cv,g_res.covered,g_res.sterr);
    return (g_res.covered==NSM && g_res.sterr==0)?0:4;
  }
  if(!strcmp(argv[1],"sustained")){
    int which=atoi(argv[2]); long long iters=atoll(argv[3]);
    const char* clk=(argc>4)?argv[4]:nullptr;
    if(which==0) sustained_run<L1,4,8,8,400000>(iters,b,"champ_L1d4s8",clk);
    else         sustained_run<L1,2,16,16,400000>(iters,b,"alt_L1d2s16",clk);
    return 0;
  }
  fprintf(stderr,"unknown cmd %s\n",argv[1]); return 2;
}
