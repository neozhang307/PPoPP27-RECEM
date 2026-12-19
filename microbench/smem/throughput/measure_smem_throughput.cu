// Sustained shared-memory bandwidth in bytes per cycle per SM: load, store and mixed,
// with bank-conflict-free addressing.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); \
  exit(1); } } while(0)

#ifdef NSM_OVERRIDE
constexpr int NSM = NSM_OVERRIDE;
#else
constexpr int NSM = 148;
#endif
constexpr int MAXW       = 8;
constexpr int SMEM_WORDS = 40960;
constexpr int REGW       = SMEM_WORDS / MAXW;

enum { OP_LD=0, OP_ST=1, OP_MIX=2 };

struct Tele { uint64_t t0,t1; uint32_t fold; };

__device__ __forceinline__ uint32_t smid(){
  uint32_t x; asm volatile("mov.u32 %0, %%smid;" : "=r"(x)); return x;
}
__device__ __forceinline__ uint64_t clk(){
  uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t;
}

__host__ __device__ __forceinline__ uint32_t seedpat(uint32_t i){
  uint32_t x=i*2654435761u; x^=x>>15; x*=0x85ebca6bu; x^=x>>13; return x & 0x7fffffffu;
}
__host__ __device__ __forceinline__ uint32_t stpat(uint32_t lane,uint32_t k){
  uint32_t x=(lane*8u+k)*0x9e3779b9u+0x7f4a7c15u; x^=x>>16; x*=0x2545f491u; x^=x>>15;
  return x | 0x80000000u;
}

template <int WB> struct Acc;
template <> struct Acc<4> {
  static constexpr int EW=1;
  __device__ __forceinline__ static void ld(uint32_t a, uint32_t* v){
    asm("ld.shared.b32 %0, [%1];" : "=r"(v[0]) : "r"(a));
  }
  __device__ __forceinline__ static void st(uint32_t a, const uint32_t* v){
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(a), "r"(v[0]));
  }
};
template <> struct Acc<8> {
  static constexpr int EW=2;
  __device__ __forceinline__ static void ld(uint32_t a, uint32_t* v){
    asm("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(v[0]), "=r"(v[1]) : "r"(a));
  }
  __device__ __forceinline__ static void st(uint32_t a, const uint32_t* v){
    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(a), "r"(v[0]), "r"(v[1]));
  }
};
template <> struct Acc<16> {
  static constexpr int EW=4;
  __device__ __forceinline__ static void ld(uint32_t a, uint32_t* v){
    asm("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(a));
  }
  __device__ __forceinline__ static void st(uint32_t a, const uint32_t* v){
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                 :: "r"(a), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]));
  }
};

template <int WB,int D,int OP> struct Geo {
  static constexpr int EW    = Acc<WB>::EW;
  static constexpr int OPW   = 32*EW;
  static constexpr int SPANW = (OP==OP_MIX) ? REGW/2 : REGW;
  static constexpr int NPOS  = SPANW/OPW;
  static constexpr int NPOSE = NPOS-D+1;
  static constexpr int STEP  = OPW*4;
  static constexpr int MAXOFF= (NPOSE-1)*STEP;
  static_assert(SPANW % OPW == 0, "span must be a whole number of op footprints");
  static_assert(NPOSE >= 2, "rotation would be constant: raise the span or lower D");
};

template <int WB,int D,int OP,int NW>
__global__ void __launch_bounds__(NW*32,1)
smem_kernel(const __grid_constant__ int iters, Tele* tele, uint32_t* sinks,
            uint32_t* smids, uint32_t* dump){
  extern __shared__ __align__(16) uint32_t dyn[];
  const int tid=(int)threadIdx.x, warp=tid>>5, lane=tid&31;
  if(tid==0) smids[blockIdx.x]=smid();

  for(int i=tid; i<SMEM_WORDS/4; i+=NW*32){
    uint4 s; const uint32_t b=(uint32_t)(4*i);
    s.x=seedpat(b); s.y=seedpat(b+1); s.z=seedpat(b+2); s.w=seedpat(b+3);
    reinterpret_cast<uint4*>(dyn)[i]=s;
  }
  __syncthreads();

  using G = Geo<WB,D,OP>;
  constexpr int EW=G::EW;
  const uint32_t sbase=(uint32_t)__cvta_generic_to_shared(dyn);
  const uint32_t rbase=sbase+(uint32_t)(warp*REGW*4);
  const uint32_t ldbase=rbase+(uint32_t)(lane*EW*4);
  const uint32_t stbase=rbase+(uint32_t)(((OP==OP_MIX)?REGW/2:0)*4)+(uint32_t)(lane*EW*4);

  uint32_t sv[EW];
  #pragma unroll
  for(int k=0;k<EW;++k) sv[k]=stpat((uint32_t)lane,(uint32_t)k);

  uint32_t v[D][EW];
  uint32_t acc=0, off=0;
  uint64_t t0=0,t1=0;

  auto fold=[&](){
    #pragma unroll
    for(int j=0;j<D;++j){
      uint32_t f=v[j][0];
      #pragma unroll
      for(int k=1;k<EW;++k) f^=v[j][k];
      acc^=f;
    }
  };

  t0=clk();
  asm volatile("" : "+r"(off));
  if constexpr(OP==OP_LD){
    #pragma unroll 1
    for(int it=0; it<iters; ++it){
      const uint32_t a=ldbase+off;
      #pragma unroll
      for(int j=0;j<D;++j) Acc<WB>::ld(a+(uint32_t)(j*G::STEP), v[j]);
      fold();
      off+=(uint32_t)G::STEP; if(off>(uint32_t)G::MAXOFF) off=0;
    }
  } else if constexpr(OP==OP_ST){
    #pragma unroll 1
    for(int it=0; it<iters; ++it){
      const uint32_t a=stbase+off;
      #pragma unroll
      for(int j=0;j<D;++j) Acc<WB>::st(a+(uint32_t)(j*G::STEP), sv);
      off+=(uint32_t)G::STEP; if(off>(uint32_t)G::MAXOFF) off=0;
    }
    acc=sv[0];
  } else {
    #pragma unroll 1
    for(int it=0; it<iters; ++it){
      const uint32_t la=ldbase+off, sa=stbase+off;
      #pragma unroll
      for(int j=0;j<D;++j){
        Acc<WB>::ld(la+(uint32_t)(j*G::STEP), v[j]);
        Acc<WB>::st(sa+(uint32_t)(j*G::STEP), sv);
      }
      fold();
      off+=(uint32_t)G::STEP; if(off>(uint32_t)G::MAXOFF) off=0;
    }
  }
  asm volatile("" : "+r"(acc));
  t1=clk();

  const size_t wi=(size_t)blockIdx.x*MAXW+(size_t)warp;
  sinks[wi*32u+(size_t)lane]=acc;
  if(lane==0) tele[wi]={t0,t1,acc};

  __syncthreads();
  if(dump && blockIdx.x==0)
    for(int i=tid; i<SMEM_WORDS; i+=NW*32) dump[i]=dyn[i];
}

struct Buffers {
  Tele* tele=nullptr; uint32_t *sink=nullptr, *smid=nullptr, *dump=nullptr;
  Buffers(){
    CK(cudaMalloc(&tele,(size_t)NSM*MAXW*sizeof(Tele)));
    CK(cudaMalloc(&sink,(size_t)NSM*MAXW*32*sizeof(uint32_t)));
    CK(cudaMalloc(&smid,(size_t)NSM*sizeof(uint32_t)));
    CK(cudaMalloc(&dump,(size_t)SMEM_WORDS*sizeof(uint32_t)));
  }
};

static double median(std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; }

static int h_ew(int wb){ return wb/4; }
static int h_opw(int wb){ return 32*h_ew(wb); }
static int h_spanw(int op){ return (op==OP_MIX)?REGW/2:REGW; }
static int h_npos(int wb,int op){ return h_spanw(op)/h_opw(wb); }
static int h_npose(int wb,int d,int op){ return h_npos(wb,op)-d+1; }
static const char* opname(int op){ return op==OP_LD?"ld":(op==OP_ST?"st":"mix"); }
static int h_nld(int op,int d){ return (op==OP_ST)?0:d; }
static int h_nst(int op,int d){ return (op==OP_LD)?0:d; }
static long long h_bytes_warp_iter(int wb,int d,int op){
  return (long long)(h_nld(op,d)+h_nst(op,d))*32*wb;
}

struct EnvResult {
  double env_med=0, env_min=0, env_max=0, env_cy_med=0, wall_ms=0, cv=0;
  int covered=0;
};

template <int WB,int D,int OP,int NW>
static void t_configure(){
  CK(cudaFuncSetAttribute(smem_kernel<WB,D,OP,NW>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM_WORDS*4));
}
template <int WB,int D,int OP,int NW>
static void t_attrs(int* regs,int* localb){
  cudaFuncAttributes a{}; CK(cudaFuncGetAttributes(&a,smem_kernel<WB,D,OP,NW>));
  *regs=a.numRegs; *localb=(int)a.localSizeBytes;
}
template <int WB,int D,int OP,int NW>
static void t_launch(int iters,Buffers& b,bool with_dump){
  smem_kernel<WB,D,OP,NW><<<NSM,NW*32,SMEM_WORDS*4>>>(
     iters,b.tele,b.sink,b.smid,with_dump?b.dump:nullptr);
}

template <int WB,int D,int OP,int NW>
static EnvResult run_one(int iters,int reps,Buffers& b){
  t_launch<WB,D,OP,NW>(std::max(1,iters/50),b,false);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  cudaEvent_t a,z; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&z));
  std::vector<Tele> ht((size_t)NSM*MAXW);
  const double blk_bytes=(double)NW*iters*h_bytes_warp_iter(WB,D,OP);
  std::vector<double> env_reps, wall_reps, cy_reps, all_env;
  int covered=0;
  for(int rep=0;rep<reps;++rep){
    CK(cudaEventRecord(a)); t_launch<WB,D,OP,NW>(iters,b,false);
    CK(cudaEventRecord(z)); CK(cudaEventSynchronize(z)); CK(cudaGetLastError());
    float ms=0; CK(cudaEventElapsedTime(&ms,a,z)); wall_reps.push_back(ms);
    CK(cudaMemcpy(ht.data(),b.tele,ht.size()*sizeof(Tele),cudaMemcpyDeviceToHost));
    std::vector<uint32_t> hs(NSM);
    CK(cudaMemcpy(hs.data(),b.smid,NSM*4,cudaMemcpyDeviceToHost));
    { std::vector<uint32_t> u(hs); std::sort(u.begin(),u.end());
      covered=(int)(std::unique(u.begin(),u.end())-u.begin()); }
    std::vector<double> env_sm, env_cy;
    for(int blk=0;blk<NSM;++blk){
      uint64_t mint0=~0ull,maxt1=0;
      for(int w=0;w<NW;++w){
        const Tele& t=ht[(size_t)blk*MAXW+w];
        if(t.t0<mint0) mint0=t.t0;
        if(t.t1>maxt1) maxt1=t.t1;
      }
      if(maxt1<=mint0) continue;
      const double envcy=(double)(maxt1-mint0);
      env_sm.push_back(blk_bytes/envcy);
      env_cy.push_back(envcy);
      all_env.push_back(blk_bytes/envcy);
    }
    env_reps.push_back(median(env_sm));
    cy_reps.push_back(median(env_cy));
  }
  EnvResult r; r.covered=covered;
  r.env_med=median(env_reps); r.env_cy_med=median(cy_reps); r.wall_ms=median(wall_reps);
  std::sort(all_env.begin(),all_env.end());
  r.env_min=all_env.front(); r.env_max=all_env.back();
  double mean=0; for(double x:env_reps) mean+=x; mean/=env_reps.size();
  double var=0; for(double x:env_reps) var+=(x-mean)*(x-mean);
  r.cv=100.0*std::sqrt(var/env_reps.size())/(mean>0?mean:1);
  cudaEventDestroy(a); cudaEventDestroy(z); return r;
}

template <int WB,int D,int OP,int NW>
static bool verify_one(Buffers& b){
  const int iters=512;
  const int EW=h_ew(WB), OPW=h_opw(WB), NPOSE=h_npose(WB,D,OP);
  t_launch<WB,D,OP,NW>(iters,b,true);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  int bad_sink=0, bad_buf=0;

  if(OP!=OP_ST){
    std::vector<uint32_t> want((size_t)NW*32);
    for(int w=0;w<NW;++w) for(int l=0;l<32;++l){
      uint32_t x=0;
      for(int it=0;it<iters;++it) for(int j=0;j<D;++j) for(int k=0;k<EW;++k)
        x^=seedpat((uint32_t)(w*REGW+l*EW+((it%NPOSE)+j)*OPW+k));
      want[(size_t)w*32+l]=x;
    }
    std::vector<uint32_t> hs((size_t)NSM*MAXW*32);
    CK(cudaMemcpy(hs.data(),b.sink,hs.size()*4,cudaMemcpyDeviceToHost));
    for(int blk=0;blk<NSM;++blk) for(int w=0;w<NW;++w) for(int l=0;l<32;++l){
      const uint32_t got=hs[((size_t)blk*MAXW+w)*32u+(size_t)l];
      if(got!=want[(size_t)w*32+l]){
        if(bad_sink<4) fprintf(stderr,"sink wb%d d%d %s nw%d blk%d w%d l%d got=%08x want=%08x\n",
                               WB,D,opname(OP),NW,blk,w,l,got,want[(size_t)w*32+l]);
        ++bad_sink;
      }
    }
  }
  { std::vector<uint32_t> hb(SMEM_WORDS);
    CK(cudaMemcpy(hb.data(),b.dump,(size_t)SMEM_WORDS*4,cudaMemcpyDeviceToHost));
    for(int i=0;i<SMEM_WORDS;++i){
      const int w=i/REGW, r=i%REGW;
      uint32_t want=seedpat((uint32_t)i);
      const bool written = (w<NW) && (OP==OP_ST || (OP==OP_MIX && r>=REGW/2));
      if(written){
        const int q=(r-((OP==OP_MIX)?REGW/2:0))%OPW;
        want=stpat((uint32_t)(q/EW),(uint32_t)(q%EW));
      }
      if(hb[i]!=want){
        if(bad_buf<4) fprintf(stderr,"buf wb%d d%d %s nw%d word%d got=%08x want=%08x\n",
                              WB,D,opname(OP),NW,i,hb[i],want);
        ++bad_buf;
      }
    }
  }
  const bool ok=(bad_sink==0&&bad_buf==0);
  printf("VERIFY,%d,%d,%s,%d,%s,sink_bad=%d,buf_bad=%d\n",
         WB,D,opname(OP),NW,ok?"PASS":"FAIL",bad_sink,bad_buf);
  return ok;
}

enum { C_CONFIG, C_VERIFY, C_RUN, C_CAL, C_COUNT, C_ATTR };
static int g_wb,g_d,g_op,g_nw,g_iters,g_reps,g_cmd,g_regs,g_localb;
static Buffers* g_b; static EnvResult g_res; static bool g_found,g_ok;

template <int WB,int D,int OP,int NW>
static void emit(){
  if(g_cmd==C_CONFIG){ t_configure<WB,D,OP,NW>(); return; }
  if(!(g_wb==WB&&g_d==D&&g_op==OP&&g_nw==NW)) return;
  g_found=true;
  t_attrs<WB,D,OP,NW>(&g_regs,&g_localb);
  switch(g_cmd){
    case C_RUN:   g_res=run_one<WB,D,OP,NW>(g_iters,g_reps,*g_b); break;
    case C_CAL:   g_res=run_one<WB,D,OP,NW>(g_iters,3,*g_b);      break;
    case C_VERIFY:g_ok =verify_one<WB,D,OP,NW>(*g_b);             break;
    case C_COUNT: t_launch<WB,D,OP,NW>(g_iters,*g_b,false);
                  CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); break;
    case C_ATTR:  break;
  }
}

#define VISIT_NW(E,WB,D,OP) E(WB,D,OP,1) E(WB,D,OP,2) E(WB,D,OP,4) E(WB,D,OP,6) E(WB,D,OP,8)
#define VISIT_OP(E,WB,D)    VISIT_NW(E,WB,D,0) VISIT_NW(E,WB,D,1) VISIT_NW(E,WB,D,2)
#define VISIT_D(E,WB)       VISIT_OP(E,WB,1) VISIT_OP(E,WB,2) VISIT_OP(E,WB,4) \
                            VISIT_OP(E,WB,8) VISIT_OP(E,WB,16)
#define VISIT_D32(E)        VISIT_OP(E,4,32) VISIT_OP(E,8,32) \
                            VISIT_NW(E,16,32,0) VISIT_NW(E,16,32,1)
#define VISIT(E)            VISIT_D(E,4) VISIT_D(E,8) VISIT_D(E,16) VISIT_D32(E)
#define EMIT_CALL(WB,D,OP,NW) emit<WB,D,OP,NW>();

static void configure_all(){ g_cmd=C_CONFIG; VISIT(EMIT_CALL) }
static void dispatch(){ g_found=false; VISIT(EMIT_CALL) }
static void parse4(char** a){ g_wb=atoi(a[2]); g_d=atoi(a[3]); g_op=atoi(a[4]); g_nw=atoi(a[5]); }

int main(int argc,char** argv){
  if(argc>1 && !strcmp(argv[1],"probe")){
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p,0));
    printf("PROBE,name=%s,cc=%d.%d,SMs=%d,compiled_NSM=%d,smemPerSM=%zu,smemPerBlockOptin=%zu,"
           "buffer=%d,regionKiB=%d\n",
           p.name,p.major,p.minor,p.multiProcessorCount,NSM,
           p.sharedMemPerMultiprocessor,p.sharedMemPerBlockOptin,SMEM_WORDS*4,REGW*4/1024);
    if(p.multiProcessorCount!=NSM)
      printf("PROBE,WARN,compiled NSM %d != device %d (rebuild with NSM=%d)\n",
             NSM,p.multiProcessorCount,p.multiProcessorCount);
    if((size_t)SMEM_WORDS*4>p.sharedMemPerBlockOptin){
      printf("PROBE,FAIL,buffer exceeds the opt-in shared-memory maximum\n"); return 3; }
    if((size_t)SMEM_WORDS*8<=p.sharedMemPerMultiprocessor){
      printf("PROBE,FAIL,two CTAs would fit: occupancy is not pinned to 1 CTA/SM\n"); return 3; }
    printf("PROBE,OK,1 CTA/SM pinned\n");
    return 0;
  }
  configure_all(); Buffers b; g_b=&b;
  if(argc<2){
    fprintf(stderr,"usage: probe | verify WB D OP NW | calibrate WB D OP NW target_cy |\n"
                   "       run WB D OP NW iters reps [clk_mhz] | count WB D OP NW iters\n"
                   "       WB in {4,8,16} bytes, D in {1,2,4,8,16}, OP 0=ld 1=st 2=mix,"
                   " NW in {1,2,4,6,8}\n");
    return 2;
  }
  if(!strcmp(argv[1],"verify")){
    parse4(argv); g_cmd=C_VERIFY; dispatch();
    if(!g_found){ printf("VERIFY,ABSENT\n"); return 7; }
    return g_ok?0:1;
  }
  if(!strcmp(argv[1],"calibrate")){
    parse4(argv); const double target=atof(argv[6]); g_iters=2000; g_cmd=C_CAL; dispatch();
    if(!g_found){ printf("CAL,ABSENT\n"); return 7; }
    const int rec=(int)llround((double)g_iters*target/std::max(1.0,g_res.env_cy_med));
    printf("CAL,%d,%d,%s,%d,envcy=%.0f,env=%.1f,rec=%d,covered=%d\n",
           g_wb,g_d,opname(g_op),g_nw,g_res.env_cy_med,g_res.env_med,rec,g_res.covered);
    return g_res.covered==NSM?0:4;
  }
  if(!strcmp(argv[1],"count")){
    parse4(argv); g_iters=atoi(argv[6]); g_cmd=C_COUNT; dispatch();
    if(!g_found){ printf("COUNT,ABSENT\n"); return 7; }
    printf("COUNT,%d,%d,%s,%d,iters=%d,ld_ops=%lld,st_ops=%lld,ld_wf=%lld,st_wf=%lld\n",
           g_wb,g_d,opname(g_op),g_nw,g_iters,
           (long long)NSM*g_nw*g_iters*h_nld(g_op,g_d),
           (long long)NSM*g_nw*g_iters*h_nst(g_op,g_d),
           (long long)NSM*g_nw*g_iters*h_nld(g_op,g_d)*h_ew(g_wb),
           (long long)NSM*g_nw*g_iters*h_nst(g_op,g_d)*h_ew(g_wb));
    return 0;
  }
  if(!strcmp(argv[1],"run")){
    parse4(argv); g_iters=atoi(argv[6]); g_reps=atoi(argv[7]);
    const double clk_mhz=(argc>8)?atof(argv[8]):0.0;
    g_cmd=C_RUN; dispatch();
    if(!g_found){ printf("RUN,ABSENT\n"); return 7; }
    const long double blk_bytes=(long double)g_nw*g_iters*h_bytes_warp_iter(g_wb,g_d,g_op);
    const double wall_s=g_res.wall_ms/1e3;
    const double gbs_wall=(double)(blk_bytes*NSM)/wall_s/1e9;
    const double implied_mhz=(wall_s>0)?g_res.env_cy_med/wall_s/1e6:0;
    const char* verdict = (g_localb>0)?"VOID-R"
                        : (g_res.covered!=NSM)?"VOID-COV" : "OK";
    printf("RUN,%s,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.0f,%.4f,%.2f,%.1f,%.1f,%lld,%d,%.3f,%d,%s\n",
           opname(g_op),g_wb*8,g_d,g_nw,g_regs,g_localb,g_iters,g_reps,
           g_res.env_med,g_res.env_min,g_res.env_max,g_res.env_cy_med,g_res.wall_ms,
           gbs_wall,implied_mhz,clk_mhz,h_bytes_warp_iter(g_wb,g_d,g_op),
           h_npose(g_wb,g_d,g_op),g_res.cv,g_res.covered,verdict);
    return (g_res.covered==NSM && g_localb==0)?0:4;
  }
  fprintf(stderr,"unknown command %s\n",argv[1]); return 2;
}
