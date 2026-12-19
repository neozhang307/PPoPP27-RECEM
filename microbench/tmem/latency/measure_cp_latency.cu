// Latency of tcgen05.cp, the copy from shared memory to TMEM.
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
template<> __device__ __forceinline__ void cp<1>(uint32_t a, uint64_t sd){
  asm volatile("tcgen05.cp.cta_group::1.128x128b [%0], %1;" :: "r"(a),"l"(sd):"memory"); }
template<> __device__ __forceinline__ void cp<2>(uint32_t a, uint64_t sd){
  asm volatile("tcgen05.cp.cta_group::1.128x256b [%0], %1;" :: "r"(a),"l"(sd):"memory"); }
static const char* cpName[3]  = {"4x256b","128x128b","128x256b"};
static const int   cpCols[3]  = {8,4,8};
static const int   cpRows[3]  = {4,128,128};
template<int S> __device__ __host__ constexpr int cpColsC(){ return S==1?4:8; }

__device__ uint32_t g_lbo = 0;
__device__ uint32_t g_sbo = 0;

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

static const int SBAR = 16;

__host__ __device__ __forceinline__ uint32_t srcw(uint32_t widx, uint32_t salt){
  return (0x5A000000u | (widx & 0x1FFFFFu)) ^ (salt * 2654435761u);
}

template<int S, int RDC>
__global__ void __launch_bounds__(32,1)
kProbe(unsigned* out, uint32_t lbo, uint32_t sbo, uint32_t salt) {
  __shared__ __align__(1024) uint32_t smem[2048];
  __shared__ __align__(16) uint32_t s_tb[4];
  __shared__ __align__(8)  uint64_t s_bar;
  const int lane = threadIdx.x & 31;
  for (int i = lane; i < 2048; i += 32) smem[i] = srcw((uint32_t)i, salt);
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_tb[0];
  const uint32_t bar  = (uint32_t)__cvta_generic_to_shared(&s_bar);
  if (lane==0) mbar_init(bar,1);
  __syncwarp();
  const uint32_t sa = (uint32_t)__cvta_generic_to_shared(&smem[0]);
  uint64_t sd = make_desc(sa, lbo, sbo, 0);
  __syncwarp();
  if (lane==0){ cp<S>(base, sd); cp_commit(bar); }
  __syncwarp();
  mbar_wait(bar, 0);
  __syncwarp();
  #pragma unroll
  for (int c=0;c<RDC;++c){ uint32_t v[1]; ld_32x32b_x1(base+(uint32_t)c, v); tm_wait_ld();
    out[c*32+lane]=v[0]; }
  __syncwarp();
  tm_dealloc(base, NCOLS);
}

template<int S, int RDC>
__global__ void __launch_bounds__(32,1)
kVerify(unsigned* outA, unsigned* outB, uint32_t lbo, uint32_t sbo) {
  __shared__ __align__(1024) uint32_t smem[2048];
  __shared__ __align__(16) uint32_t s_tb[4];
  __shared__ __align__(8)  uint64_t s_bar;
  const int lane = threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_tb[0];
  const uint32_t bar  = (uint32_t)__cvta_generic_to_shared(&s_bar);
  const uint32_t sa   = (uint32_t)__cvta_generic_to_shared(&smem[0]);
  uint64_t sd = make_desc(sa, lbo, sbo, 0);
  uint32_t phase=0;
  if (lane==0) mbar_init(bar,1);
  __syncwarp();
  #pragma unroll
  for (int pass=0; pass<2; ++pass){
    uint32_t salt = pass? 0xBEEF1234u : 0x0u;
    for (int i=lane;i<2048;i+=32) smem[i]=srcw((uint32_t)i,salt);
    __syncwarp();
    if (lane==0){ cp<S>(base, sd); cp_commit(bar); }
    __syncwarp();
    mbar_wait(bar, phase); phase^=1;
    __syncwarp();
    unsigned* o = pass? outB : outA;
    #pragma unroll
    for (int c=0;c<RDC;++c){ uint32_t v[1]; ld_32x32b_x1(base+(uint32_t)c,v); tm_wait_ld();
      o[c*32+lane]=v[0]; }
    __syncwarp();
  }
  tm_dealloc(base, NCOLS);
}

template<int S>
__global__ void __launch_bounds__(32,1)
kCpChain(unsigned long long* out, unsigned* sink, int R) {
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
  const uint64_t sd   = make_desc(sa, g_lbo, g_sbo, 0);
  if (lane==0) mbar_init(bar,1);
  __syncwarp();
  uint32_t addr=base, v[1]={0}, phase=0;
  long long t0,t1,t2,t3;
  t0=clock64();
  #pragma unroll 1
  for(int r=0;r<R;++r){ if(lane==0){ cp<S>(addr,sd); cp_commit(bar); } mbar_wait(bar,phase); phase^=1;
    ld_32x32b_x1(addr,v); tm_wait_ld(); addr=base+(v[0]&0u); }
  t1=clock64();
  t2=clock64();
  #pragma unroll 1
  for(int r=0;r<3*R;++r){ if(lane==0){ cp<S>(addr,sd); cp_commit(bar); } mbar_wait(bar,phase); phase^=1;
    ld_32x32b_x1(addr,v); tm_wait_ld(); addr=base+(v[0]&0u); }
  t3=clock64();
  sink[lane]=addr^v[0];
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if(lane==0){ out[0]=(unsigned long long)(t1-t0); out[1]=(unsigned long long)(t3-t2); out[2]=base; }
}

template<int S, bool FENCE, bool GENDEP>
__global__ void __launch_bounds__(32,1)
kCpChainV(unsigned long long* out, unsigned* sink, int R) {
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
  const uint64_t sd   = make_desc(sa, g_lbo, g_sbo, 0);
  if (lane==0) mbar_init(bar,1);
  __syncwarp();
  uint32_t addr=base, v[1]={0}, phase=0;
  long long t0,t1,t2,t3;
  t0=clock64();
  #pragma unroll 1
  for(int r=0;r<R;++r){ if(lane==0){ cp<S>(addr,sd); cp_commit(bar); } mbar_wait(bar,phase); phase^=1;
    if(FENCE) tm_fence_after();
    ld_32x32b_x1(addr,v); tm_wait_ld(); addr = GENDEP ? base+v[0] : base+(v[0]&0u); }
  t1=clock64();
  t2=clock64();
  #pragma unroll 1
  for(int r=0;r<3*R;++r){ if(lane==0){ cp<S>(addr,sd); cp_commit(bar); } mbar_wait(bar,phase); phase^=1;
    if(FENCE) tm_fence_after();
    ld_32x32b_x1(addr,v); tm_wait_ld(); addr = GENDEP ? base+v[0] : base+(v[0]&0u); }
  t3=clock64();
  sink[lane]=addr^v[0];
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if(lane==0){ out[0]=(unsigned long long)(t1-t0); out[1]=(unsigned long long)(t3-t2); out[2]=base; }
}

template<int S, int D>
__global__ void __launch_bounds__(32,1)
kCpIssue(unsigned long long* out, unsigned* sink, int R) {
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
  const uint64_t sd   = make_desc(sa, g_lbo, g_sbo, 0);
  constexpr int CS = cpColsC<S>();
  uint32_t taddr[D];
  #pragma unroll
  for(int o=0;o<D;++o) taddr[o]=base+(uint32_t)(o*CS);
  if (lane==0) mbar_init(bar,1);
  __syncwarp();
  uint32_t phase=0;
  long long t0,t1,t2,t3;
  t0=clock64();
  #pragma unroll 1
  for(int r=0;r<R;++r){ if(lane==0){ _Pragma("unroll") for(int o=0;o<D;++o) cp<S>(taddr[o],sd); cp_commit(bar); }
    mbar_wait(bar,phase); phase^=1; }
  t1=clock64();
  t2=clock64();
  #pragma unroll 1
  for(int r=0;r<3*R;++r){ if(lane==0){ _Pragma("unroll") for(int o=0;o<D;++o) cp<S>(taddr[o],sd); cp_commit(bar); }
    mbar_wait(bar,phase); phase^=1; }
  t3=clock64();
  uint32_t vb[1]; ld_32x32b_x1(base,vb); tm_wait_ld();
  sink[lane]=vb[0];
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

typedef void (*KFn)(unsigned long long*, unsigned*, int);
static const char* gpu(){ const char* e=getenv("CUDA_VISIBLE_DEVICES"); return e?e:"?"; }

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
  printf("  %-11s %-2s %-14s d=%-2d : %10.4f  (aux %9.4f, R=%d, cv %.1f%%) %s\n",
         fam,op,kind,d,val,aux,R,cv,note);
}

template<int S,int RDC>
static void runProbe(unsigned* d_rb, uint32_t lbo, uint32_t sbo, uint32_t salt, unsigned* h){
  kProbe<S,RDC><<<1,32>>>(d_rb,lbo,sbo,salt);
  cudaError_t e=cudaDeviceSynchronize();
  if(e!=cudaSuccess){ for(int i=0;i<RDC*32;++i) h[i]=0xFFFFFFFFu; cudaGetLastError(); return; }
  CK(cudaMemcpy(h,d_rb,RDC*32*sizeof(unsigned),cudaMemcpyDeviceToHost));
}

static void analyze(const unsigned* h,int n,int& nz,int& distinct){
  nz=0; std::vector<unsigned> u;
  for(int i=0;i<n;++i){ if(h[i]!=0u && h[i]!=0xFFFFFFFFu){ nz++; u.push_back(h[i]); } }
  std::sort(u.begin(),u.end()); u.erase(std::unique(u.begin(),u.end()),u.end());
  distinct=(int)u.size();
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
  const char* mode = argc>1?argv[1]:"sweep";
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p,0));
  printf("=== cp_latency (%s) on %s, CUDA_VISIBLE_DEVICES=%s ===\n",mode,p.name,gpu());
  unsigned long long* d_out; unsigned* d_sink; unsigned* d_rb;
  CK(cudaMalloc(&d_out,8*sizeof(unsigned long long)));
  CK(cudaMalloc(&d_sink,64*sizeof(unsigned)));
  CK(cudaMalloc(&d_rb,32*32*sizeof(unsigned)));

  if(!strcmp(mode,"probe")){
    const int RDC=16;
    unsigned h[RDC*32], hB[RDC*32];
    uint32_t cand[]={16,32,64,128,256,512,1024,2048};
    for(int si=0; si<3; ++si){
      printf("\n#### shape %s (rows=%d, cols=%d) ####\n",cpName[si],cpRows[si],cpCols[si]);
      for(uint32_t lbo:cand) for(uint32_t sbo:cand){
        if(si==0){ runProbe<0,RDC>(d_rb,lbo,sbo,0u,h); runProbe<0,RDC>(d_rb,lbo,sbo,0xBEEFu,hB); }
        else if(si==1){ runProbe<1,RDC>(d_rb,lbo,sbo,0u,h); runProbe<1,RDC>(d_rb,lbo,sbo,0xBEEFu,hB); }
        else { runProbe<2,RDC>(d_rb,lbo,sbo,0u,h); runProbe<2,RDC>(d_rb,lbo,sbo,0xBEEFu,hB); }
        int nz,dc,nzB,dcB; analyze(h,RDC*32,nz,dc); analyze(hB,RDC*32,nzB,dcB);
        int changed=0; for(int i=0;i<RDC*32;++i) if(h[i]!=hB[i]) changed++;
        bool faulted = (h[0]==0xFFFFFFFFu);
        if(faulted){  continue; }
        if(nz>0 && dc>1 && changed>0){
          printf("  LBO=%-5u SBO=%-5u : nz=%-3d distinct=%-3d changed=%-3d  col0[lanes0-3]=%08x %08x %08x %08x\n",
                 lbo,sbo,nz,dc,changed,h[0],h[1],h[2],h[3]);
        }
      }
    }
    return 0;
  }

  if(!strcmp(mode,"map")){
    if(argc<5){ fprintf(stderr,"map <shape 0-2> <lbo> <sbo>\n"); return 1; }
    int si=atoi(argv[2]); uint32_t lbo=atoi(argv[3]), sbo=atoi(argv[4]);
    const int RDC=16; unsigned h[RDC*32];
    if(si==0) runProbe<0,RDC>(d_rb,lbo,sbo,0u,h);
    else if(si==1) runProbe<1,RDC>(d_rb,lbo,sbo,0u,h);
    else runProbe<2,RDC>(d_rb,lbo,sbo,0u,h);
    printf("map %s LBO=%u SBO=%u (value 0x5Axxxxxx low21=srcword index):\n",cpName[si],lbo,sbo);
    for(int c=0;c<RDC;++c){ printf("col%02d:",c);
      for(int l=0;l<8;++l){ unsigned v=h[c*32+l]; printf(" L%d=", l);
        if((v&0xFF000000u)==0x5A000000u) printf("w%-5u",v&0x1FFFFFu); else printf("%08x",v); }
      printf("\n"); }
    return 0;
  }

  if(!strcmp(mode,"verify")){
    if(argc<5){ fprintf(stderr,"verify <lbo0> <sbo0> <lbo1> <sbo1> <lbo2> <sbo2>\n  (uses g_lbo per shape via args)\n"); return 1; }
    uint32_t L[3]={(uint32_t)atoi(argv[2]),(uint32_t)atoi(argv[4]),(uint32_t)atoi(argv[6])};
    uint32_t Sb[3]={(uint32_t)atoi(argv[3]),(uint32_t)atoi(argv[5]),(uint32_t)atoi(argv[7])};
    const int RDC=16; int bad=0;
    unsigned *dA,*dB; CK(cudaMalloc(&dA,RDC*32*4)); CK(cudaMalloc(&dB,RDC*32*4));
    for(int si=0;si<3;++si){
      unsigned hA0[RDC*32],hA1[RDC*32],hB[RDC*32];
      for(int t=0;t<3;++t){
        if(si==0) kVerify<0,RDC><<<1,32>>>(dA,dB,L[0],Sb[0]);
        else if(si==1) kVerify<1,RDC><<<1,32>>>(dA,dB,L[1],Sb[1]);
        else kVerify<2,RDC><<<1,32>>>(dA,dB,L[2],Sb[2]);
        CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
        unsigned* dstA = t==0?hA0:hA1;
        CK(cudaMemcpy(dstA,dA,RDC*32*4,cudaMemcpyDeviceToHost));
        if(t==0) CK(cudaMemcpy(hB,dB,RDC*32*4,cudaMemcpyDeviceToHost));
      }
      std::vector<std::pair<int,uint32_t>> cells;
      if(si==0){ for(int c=0;c<8;++c) cells.push_back({c*32+0,(uint32_t)c}); }
      else { for(int c=0;c<4;++c) for(int l=0;l<32;++l) cells.push_back({c*32+l,(uint32_t)(4*l+c)});
             if(si==2) for(int c=4;c<8;++c) for(int l=0;l<32;++l) cells.push_back({c*32+l,(uint32_t)(512+4*l+(c-4))}); }
      int bitexact=1, detOK=1, changed=0; std::vector<unsigned> uu;
      for(auto&pr:cells){ int idx=pr.first; uint32_t w=pr.second;
        if(hA0[idx]!=srcw(w,0u)) bitexact=0;
        if(hA0[idx]!=hA1[idx]) detOK=0;
        if(hA0[idx]!=hB[idx]) changed++;
        uu.push_back(hA0[idx]); }
      std::sort(uu.begin(),uu.end()); uu.erase(std::unique(uu.begin(),uu.end()),uu.end());
      int distinct=(int)uu.size(), ncells=(int)cells.size();
      int pass = (bitexact && detOK && changed==ncells && distinct==ncells && ncells>0);
      printf("verify %-9s LBO=%u SBO=%u: cells=%d bitexact=%d det=%d datadep=%d/%d distinct=%d -> %s\n",
             cpName[si],L[si],Sb[si],ncells,bitexact,detOK,changed,ncells,distinct, pass?"PASS":"FAIL");
      if(!pass) bad=1;
    }
    cudaFree(dA); cudaFree(dB);
    printf(bad?"CP VERIFY FAIL\n":"CP VERIFY PASS (3 shapes, 3 runs, live+deterministic+data-dependent)\n");
    return bad;
  }

  if(!strcmp(mode,"chain") || !strcmp(mode,"handshake") || !strcmp(mode,"decompose")){
    if(argc<5){ fprintf(stderr,"%s <shape_idx 0|1|2> <lbo> <sbo> [csv]\n",mode); return 1; }
    const int si=atoi(argv[2]);
    { uint32_t l=(uint32_t)atoi(argv[3]), sb=(uint32_t)atoi(argv[4]);
      CK(cudaMemcpyToSymbol(g_lbo,&l,4)); CK(cudaMemcpyToSymbol(g_sbo,&sb,4));
      printf("descriptor: shape_idx=%d LBO=%u SBO=%u\n", si, l, sb); }
    const char* csvp = argc>5 ? argv[5] : nullptr;
    if(csvp){ bool ex=false; FILE* t=fopen(csvp,"r"); if(t){ex=true;fclose(t);}
      g_csv=fopen(csvp,"a"); if(!ex) fprintf(g_csv,"family,op,kind,d,sassf,value_cy,aux,R,cv_pct,gpu,note\n"); }
    Meas ma=measure((KFn)kLdAnchor,d_out,d_sink,1.0);
    const double ld=ma.batch_med;
    row("ld_anchor","ld","sync_chain",1,1,ld,0,ma.R,ma.cv,"session ld anchor (.32x32b.x1); the subtrahend");
    printf("ld_anchor (this session)   = %10.4f cy   [subtrahend for every derived row]\n", ld);
    KFn kb[3]={(KFn)kCpChainV<0,false,false>,(KFn)kCpChainV<1,false,false>,(KFn)kCpChainV<2,false,false>};
    KFn kd[3]={(KFn)kCpChainV<0,false,true >,(KFn)kCpChainV<1,false,true >,(KFn)kCpChainV<2,false,true >};
    KFn kf[3]={(KFn)kCpChainV<0,true ,false>,(KFn)kCpChainV<1,true ,false>,(KFn)kCpChainV<2,true ,false>};
    KFn kx[3]={(KFn)kCpChainV<0,true ,true >,(KFn)kCpChainV<1,true ,true >,(KFn)kCpChainV<2,true ,true >};
    const bool want_fence = (getenv("RECEM_FENCE") && atoi(getenv("RECEM_FENCE"))!=0);
    char ctx[96]; snprintf(ctx,96,"shape_idx=%d LBO=%s SBO=%s fence=%s", si, argv[3], argv[4], want_fence?"ON":"OFF");
    if(!strcmp(mode,"handshake")){
      Meas m = want_fence ? measure(kf[si],d_out,d_sink,5.0) : measure(kb[si],d_out,d_sink,5.0);
      lat_add(want_fence?"handshake (non-dependent, fence ON)":"handshake (non-dependent)","handshake",m.batch_med,ld,1);
      row("cp","cp","handshake_raw",1,1,m.batch_med,0,m.R,m.cv,"cp+commit+wait+non-dependent ld");
      row("cp","cp","handshake_derived",1,1,m.batch_med-ld,ld,m.R,m.cv,"CROSS-CHECK row");
      lat_table("tcgen05.cp", ld, ctx);
    } else if(!strcmp(mode,"chain")){
      Meas m = want_fence ? measure(kx[si],d_out,d_sink,5.0) : measure(kd[si],d_out,d_sink,5.0);
      lat_add(want_fence?"chain (dependent consumer, fence ON)":"chain (dependent consumer)","chain",m.batch_med,ld,1);
      row("cp","cp","chain_raw",1,1,m.batch_med,0,m.R,m.cv,"cp+commit+wait+GENUINELY dependent ld");
      row("cp","cp","chain_derived",1,1,m.batch_med-ld,ld,m.R,m.cv,"CANONICAL: raw - session ld anchor");
      lat_table("tcgen05.cp", ld, ctx);
    } else {
      Meas b=measure(kb[si],d_out,d_sink,5.0);
      Meas d=measure(kd[si],d_out,d_sink,5.0);
      Meas f=measure(kf[si],d_out,d_sink,5.0);
      Meas x=measure(kx[si],d_out,d_sink,5.0);
      lat_add("handshake (non-dependent, fence OFF)","handshake",b.batch_med,ld,1);
      lat_add("chain (dependent consumer, fence OFF)","chain",   d.batch_med,ld,1);
      lat_add("handshake (non-dependent, fence ON)","handshake", f.batch_med,ld,1);
      lat_add("chain (dependent consumer, fence ON)","chain",    x.batch_med,ld,1);
      lat_add_delta("fence cost alone",  f.batch_med-b.batch_med);
      lat_add_delta("fence cost with dependency present",      x.batch_med-d.batch_med);
      lat_add_delta("dependency cost alone", d.batch_med-b.batch_med);
      lat_add_delta("combined minus the sum of the separate costs", x.batch_med-f.batch_med-d.batch_med+b.batch_med);
      lat_table("tcgen05.cp", ld, ctx);
      decompose_table("cp","cp",ld,b.batch_med,d.batch_med,f.batch_med,x.batch_med);
    }
    if(g_csv) fclose(g_csv);
    return 0;
  }

  if(!strcmp(mode,"sweep")){
    if(argc<9){ fprintf(stderr,"sweep <csv> <lbo0> <sbo0> <lbo1> <sbo1> <lbo2> <sbo2>\n"); return 1; }
    const char* csvp=argv[2];
    uint32_t L[3]={(uint32_t)atoi(argv[3]),(uint32_t)atoi(argv[5]),(uint32_t)atoi(argv[7])};
    uint32_t Sb[3]={(uint32_t)atoi(argv[4]),(uint32_t)atoi(argv[6]),(uint32_t)atoi(argv[8])};
    bool ex=false; { FILE* t=fopen(csvp,"r"); if(t){ex=true;fclose(t);} }
    g_csv=fopen(csvp,"a"); if(!ex) fprintf(g_csv,"family,op,kind,d,sassf,value_cy,aux,R,cv_pct,gpu,note\n");

    { Meas m=measure((KFn)kLdAnchor,d_out,d_sink,1.0);
      row("ld_anchor","ld","sync_chain",1,1,m.batch_med,0,m.R,m.cv,"pure .32x32b.x1 chain (must=30.50+-0.5)"); }
    double ldanchor=0; { unsigned long long h[3]; CK(cudaMemcpy(h,d_out,3*8,cudaMemcpyDeviceToHost)); }
    { Meas m=measure((KFn)kLdAnchor,d_out,d_sink,1.0); ldanchor=m.batch_med; }

    KFn chainK[3]={(KFn)kCpChain<0>,(KFn)kCpChain<1>,(KFn)kCpChain<2>};
    for(int si=0;si<3;++si){
      CK(cudaMemcpyToSymbol(g_lbo,&L[si],4)); CK(cudaMemcpyToSymbol(g_sbo,&Sb[si],4));
      char fam[32]; snprintf(fam,32,"cp_%s",cpName[si]);
      Meas mc=measure(chainK[si],d_out,d_sink,5.0);
      row(fam,"cp","cp_chain_raw",1,1,mc.batch_med,0,mc.R,mc.cv,"cp+commit+mbar_wait+ld dep chain");
      row(fam,"cp","cp_lat_minus_ld",1,1,mc.batch_med-ldanchor,ldanchor,mc.R,mc.cv,"chain_raw - same-binary ld anchor");
      std::vector<int> ds; std::vector<double> tv;
      KFn issK[6];
      if(si==0){ KFn a[6]={(KFn)kCpIssue<0,1>,(KFn)kCpIssue<0,2>,(KFn)kCpIssue<0,3>,(KFn)kCpIssue<0,4>,(KFn)kCpIssue<0,6>,(KFn)kCpIssue<0,8>}; memcpy(issK,a,sizeof a); }
      else if(si==1){ KFn a[6]={(KFn)kCpIssue<1,1>,(KFn)kCpIssue<1,2>,(KFn)kCpIssue<1,3>,(KFn)kCpIssue<1,4>,(KFn)kCpIssue<1,6>,(KFn)kCpIssue<1,8>}; memcpy(issK,a,sizeof a); }
      else { KFn a[6]={(KFn)kCpIssue<2,1>,(KFn)kCpIssue<2,2>,(KFn)kCpIssue<2,3>,(KFn)kCpIssue<2,4>,(KFn)kCpIssue<2,6>,(KFn)kCpIssue<2,8>}; memcpy(issK,a,sizeof a); }
      int dvals[6]={1,2,3,4,6,8};
      printf("-- %s cp issue sweep --\n",fam);
      for(int i=0;i<6;++i){ Meas m=measure(issK[i],d_out,d_sink,5.0);
        printf("   cp d=%-2d batch=%.3f cy (%.3f/op)\n",dvals[i],m.batch_med,m.batch_med/dvals[i]);
        ds.push_back(dvals[i]); tv.push_back(m.batch_med); }
      std::vector<double> mg; for(size_t i=2;i+1<ds.size();++i) mg.push_back((tv[i+1]-tv[i])/(ds[i+1]-ds[i]));
      std::sort(mg.begin(),mg.end()); double slope=mg[mg.size()/2];
      row(fam,"cp","cp_issue",8,1,slope,tv[0],0,0,"marginal cy/op large-d (blocking if ~= chain_raw)");
    }
    if(g_csv) fclose(g_csv);
    return 0;
  }

  if(!strcmp(mode,"count")){
    if(argc<6){ fprintf(stderr,"count <shape 0-2> <kind chain|issue> <d> <R> [lbo sbo]\n"); return 1; }
    int si=atoi(argv[2]); const char* kind=argv[3]; int d=atoi(argv[4]); int R=atoi(argv[5]);
    if(argc>=8){ uint32_t l=atoi(argv[6]),s=atoi(argv[7]); CK(cudaMemcpyToSymbol(g_lbo,&l,4)); CK(cudaMemcpyToSymbol(g_sbo,&s,4)); }
    if(!strcmp(kind,"chain")){
      if(si==0)kCpChain<0><<<1,32>>>(d_out,d_sink,R); else if(si==1)kCpChain<1><<<1,32>>>(d_out,d_sink,R); else kCpChain<2><<<1,32>>>(d_out,d_sink,R);
    } else if(!strcmp(kind,"ld_anchor")){
      kLdAnchor<<<1,32>>>(d_out,d_sink,R);
    } else {
      #define ISS(SI) { if(d==1)kCpIssue<SI,1><<<1,32>>>(d_out,d_sink,R); else if(d==2)kCpIssue<SI,2><<<1,32>>>(d_out,d_sink,R); \
        else if(d==3)kCpIssue<SI,3><<<1,32>>>(d_out,d_sink,R); else if(d==4)kCpIssue<SI,4><<<1,32>>>(d_out,d_sink,R); \
        else if(d==6)kCpIssue<SI,6><<<1,32>>>(d_out,d_sink,R); else kCpIssue<SI,8><<<1,32>>>(d_out,d_sink,R); }
      if(si==0)ISS(0) else if(si==1)ISS(1) else ISS(2)
    }
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    return 0;
  }
  fprintf(stderr,"unknown mode %s\n",mode); return 1;
}
