// Latency of tcgen05.ld and tcgen05.st for every shape, with shared-memory load and warp
// shuffle as reference rows.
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
static const int SPLIT = 256;

__host__ __device__ __forceinline__ uint32_t seedv(uint32_t lane, uint32_t col) {
  return (lane * 2654435761u) ^ (col * 2246822519u) ^ 0x9E3779B9u;
}

template<int F> struct Fam;
#define FAMDEF(ID, NREG_, SASSF_, COLS_, LD_, ST_)                              \
  template<> struct Fam<ID> {                                                   \
    static constexpr int NREG = NREG_, SASSF = SASSF_, COLS = COLS_;            \
    static constexpr const char* name = #ID;                                    \
    __device__ static void ld(uint32_t a, uint32_t* v) { LD_(a, v); }           \
    __device__ static void st(uint32_t a, const uint32_t* v) { ST_(a, v); }     \
  };
FAMDEF(0, 1, 1, 1, ld_32x32b_x1,  st_32x32b_x1)
FAMDEF(1, 1, 1, 2, ld_16x64b_x1,  st_16x64b_x1)
FAMDEF(2, 2, 1, 4, ld_16x128b_x1, st_16x128b_x1)
FAMDEF(3, 4, 1, 8, ld_16x256b_x1, st_16x256b_x1)
__device__ __forceinline__ void ld_bx2(uint32_t a, uint32_t* v){ ld_16x32bx2_x1<SPLIT>(a,v); }
__device__ __forceinline__ void st_bx2(uint32_t a, const uint32_t* v){ st_16x32bx2_x1<SPLIT>(a,v); }
FAMDEF(4, 1, 2, 1, ld_bx2, st_bx2)
static const char* famName[5] = {"32x32b","16x64b","16x128b","16x256b","16x32bx2"};
static const int   famNREG[5] = {1,1,2,4,1};
static const int   famSASSF[5]= {1,1,1,1,2};

__device__ __forceinline__ void seed_all(uint32_t base, int lane) {
  for (int g4 = 0; g4 < 16; g4 += 4) {
    #pragma unroll
    for (int g = g4; g < g4 + 4; ++g) {
      uint32_t src[32];
      #pragma unroll
      for (int k = 0; k < 32; ++k) src[k] = seedv(lane, g * 32 + k);
      st_32x32b_x32(base + (uint32_t)(g * 32), src);
    }
    tm_wait_st();
  }
}

template<int F, int D>
__global__ void __launch_bounds__(32,1)
kLd(unsigned long long* out, unsigned* sink, int R) {
  __shared__ __align__(16) uint32_t s_tb[4];
  const int lane = threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_tb[0];
  seed_all(base, lane);
  __syncwarp();
  constexpr int NR = Fam<F>::NREG, CS = Fam<F>::COLS;
  uint32_t addr[D];
  #pragma unroll
  for (int o = 0; o < D; ++o) addr[o] = base + (uint32_t)(o * CS);
  uint32_t v[D][NR];
  uint32_t acc = 0;

  #pragma unroll
  for (int o = 0; o < D; ++o) Fam<F>::ld(addr[o], v[o]);
  acc += v[D-1][0];
  __syncwarp();

  long long t0,t1,t2,t3;
  t0 = clock64();
  #pragma unroll 1
  for (int r=0;r<R;++r){ _Pragma("unroll") for(int o=0;o<D;++o) Fam<F>::ld(addr[o], v[o]); acc += v[D-1][0]; }
  t1 = clock64();
  t2 = clock64();
  #pragma unroll 1
  for (int r=0;r<3*R;++r){ _Pragma("unroll") for(int o=0;o<D;++o) Fam<F>::ld(addr[o], v[o]); acc += v[D-1][0]; }
  t3 = clock64();

  #pragma unroll
  for (int o=0;o<D;++o) { _Pragma("unroll") for (int k=0;k<NR;++k) acc ^= v[o][k]; }
  sink[lane]=acc;
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if(lane==0){ out[0]=(unsigned long long)(t1-t0); out[1]=(unsigned long long)(t3-t2); out[2]=base; }
}

template<int F, int D>
__global__ void __launch_bounds__(32,1)
kSt(unsigned long long* out, unsigned* sink, int R) {
  __shared__ __align__(16) uint32_t s_tb[4];
  const int lane = threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_tb[0];
  seed_all(base, lane);
  __syncwarp();
  constexpr int NR = Fam<F>::NREG, CS = Fam<F>::COLS;
  uint32_t addr[D];
  #pragma unroll
  for (int o=0;o<D;++o) addr[o]=base+(uint32_t)(o*CS);
  uint32_t sv[NR];
  #pragma unroll
  for (int k=0;k<NR;++k) sv[k]=seedv(lane,(uint32_t)k);

  #pragma unroll
  for (int o=0;o<D;++o) Fam<F>::st(addr[o], sv);
  tm_wait_st();
  __syncwarp();

  long long t0,t1,t2,t3;
  t0=clock64();
  #pragma unroll 1
  for(int r=0;r<R;++r){ _Pragma("unroll") for(int o=0;o<D;++o) Fam<F>::st(addr[o],sv); tm_wait_st(); }
  t1=clock64();
  t2=clock64();
  #pragma unroll 1
  for(int r=0;r<3*R;++r){ _Pragma("unroll") for(int o=0;o<D;++o) Fam<F>::st(addr[o],sv); tm_wait_st(); }
  t3=clock64();

  uint32_t vb[NR]; Fam<F>::ld(base, vb); tm_wait_ld();
  uint32_t acc=0; _Pragma("unroll") for(int k=0;k<NR;++k) acc^=vb[k];
  sink[lane]=acc;
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if(lane==0){ out[0]=(unsigned long long)(t1-t0); out[1]=(unsigned long long)(t3-t2); out[2]=base; }
}

template<int F, int D, int FENCE>
__global__ void __launch_bounds__(32,1)
kStFence(unsigned long long* out, unsigned* sink, int R) {
  __shared__ __align__(16) uint32_t s_tb[4];
  const int lane = threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_tb[0];
  seed_all(base, lane);
  __syncwarp();
  constexpr int NR = Fam<F>::NREG, CS = Fam<F>::COLS;
  uint32_t sv[NR];
  #pragma unroll
  for (int k=0;k<NR;++k) sv[k]=seedv(lane,(uint32_t)k);
  long long t0,t1,t2,t3;
  t0=clock64();
  #pragma unroll 1
  for(int r=0;r<R;++r){ _Pragma("unroll") for(int o=0;o<D;++o) Fam<F>::st(base+(uint32_t)(((r+o)&31)*CS), sv); if(FENCE) tm_wait_st(); }
  t1=clock64();
  t2=clock64();
  #pragma unroll 1
  for(int r=0;r<3*R;++r){ _Pragma("unroll") for(int o=0;o<D;++o) Fam<F>::st(base+(uint32_t)(((r+o)&31)*CS), sv); if(FENCE) tm_wait_st(); }
  t3=clock64();
  uint32_t vb[NR]; Fam<F>::ld(base, vb); tm_wait_ld();
  uint32_t acc=0; _Pragma("unroll") for(int k=0;k<NR;++k) acc^=vb[k];
  sink[lane]=acc;
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if(lane==0){ out[0]=(unsigned long long)(t1-t0); out[1]=(unsigned long long)(t3-t2); out[2]=base; }
}

template<int F>
__global__ void __launch_bounds__(32,1)
kChainLd(unsigned long long* out, unsigned* sink, int R) {
  __shared__ __align__(16) uint32_t s_tb[4];
  const int lane = threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base = s_tb[0];
  seed_all(base, lane);
  constexpr int NR = Fam<F>::NREG;
  { uint32_t z[NR]; _Pragma("unroll") for(int k=0;k<NR;++k) z[k]=0; Fam<F>::st(base, z); tm_wait_st(); }
  __syncwarp();
  uint32_t addr=base, v[NR];
  #pragma unroll
  for(int k=0;k<NR;++k) v[k]=0;
  long long t0,t1,t2,t3;
  t0=clock64();
  #pragma unroll 1
  for(int r=0;r<R;++r){ Fam<F>::ld(addr,v); addr = base + v[0]; }
  t1=clock64();
  t2=clock64();
  #pragma unroll 1
  for(int r=0;r<3*R;++r){ Fam<F>::ld(addr,v); addr = base + v[0]; }
  t3=clock64();
  uint32_t acc=addr; _Pragma("unroll") for(int k=0;k<NR;++k) acc^=v[k];
  sink[lane]=acc;
  __syncwarp();
  tm_dealloc(base, NCOLS);
  if(lane==0){ out[0]=(unsigned long long)(t1-t0); out[1]=(unsigned long long)(t3-t2); out[2]=base; }
}

template<int D>
__global__ void __launch_bounds__(32,1)
kLdsIssue(unsigned long long* out, unsigned* sink, int R) {
  __shared__ uint32_t sm[64];
  const int lane = threadIdx.x & 31;
  #pragma unroll
  for(int i=lane;i<64;i+=32){ int pair=i&~1, other=(i&1)?pair:pair+1;
    sm[i]=(uint32_t)__cvta_generic_to_shared(&sm[other]); }
  __syncwarp();
  uint32_t off[D];
  #pragma unroll
  for(int c=0;c<D;++c) off[c]=(uint32_t)__cvta_generic_to_shared(&sm[2*c]);
  long long t0,t1,t2,t3;
  t0=clock64();
  #pragma unroll 1
  for(int r=0;r<R;++r){ _Pragma("unroll") for(int c=0;c<D;++c) asm volatile("ld.shared.u32 %0,[%0];":"+r"(off[c])); }
  t1=clock64();
  t2=clock64();
  #pragma unroll 1
  for(int r=0;r<3*R;++r){ _Pragma("unroll") for(int c=0;c<D;++c) asm volatile("ld.shared.u32 %0,[%0];":"+r"(off[c])); }
  t3=clock64();
  uint32_t acc=0; _Pragma("unroll") for(int c=0;c<D;++c) acc^=off[c];
  sink[lane]=acc;
  if(lane==0){ out[0]=(unsigned long long)(t1-t0); out[1]=(unsigned long long)(t3-t2); out[2]=0; }
}

__global__ void __launch_bounds__(32,1)
kLdsChain(unsigned long long* out, unsigned* sink, int R) {
  __shared__ uint32_t sm[64];
  const int lane = threadIdx.x & 31;
  #pragma unroll
  for(int i=lane;i<64;i+=32) sm[i]=(uint32_t)__cvta_generic_to_shared(&sm[(i+1)&63]);
  __syncwarp();
  uint32_t off=(uint32_t)__cvta_generic_to_shared(&sm[0]);
  long long t0,t1,t2,t3;
  t0=clock64();
  #pragma unroll 1
  for(int r=0;r<R;++r) asm volatile("ld.shared.u32 %0,[%0];":"+r"(off));
  t1=clock64();
  t2=clock64();
  #pragma unroll 1
  for(int r=0;r<3*R;++r) asm volatile("ld.shared.u32 %0,[%0];":"+r"(off));
  t3=clock64();
  sink[lane]=off;
  if(lane==0){ out[0]=(unsigned long long)(t1-t0); out[1]=(unsigned long long)(t3-t2); out[2]=0; }
}

template<int D>
__global__ void __launch_bounds__(32,1)
kShflIssue(unsigned long long* out, unsigned* sink, int R) {
  const int lane = threadIdx.x & 31;
  uint32_t v[D];
  #pragma unroll
  for(int c=0;c<D;++c) v[c]=seedv(0u,(uint32_t)(lane+c));
  uint32_t acc=0;
  long long t0,t1,t2,t3;
  t0=clock64();
  #pragma unroll 1
  for(int r=0;r<R;++r){ _Pragma("unroll") for(int c=0;c<D;++c) v[c]=__shfl_sync(0xffffffffu,v[c],(lane+2*c+1)&31); acc+=v[D-1]; }
  t1=clock64();
  t2=clock64();
  #pragma unroll 1
  for(int r=0;r<3*R;++r){ _Pragma("unroll") for(int c=0;c<D;++c) v[c]=__shfl_sync(0xffffffffu,v[c],(lane+2*c+1)&31); acc+=v[D-1]; }
  t3=clock64();
  #pragma unroll
  for(int c=0;c<D;++c) acc^=v[c];
  sink[lane]=acc;
  if(lane==0){ out[0]=(unsigned long long)(t1-t0); out[1]=(unsigned long long)(t3-t2); out[2]=0; }
}

__global__ void __launch_bounds__(32,1)
kShflChain(unsigned long long* out, unsigned* sink, int R) {
  const int lane = threadIdx.x & 31;
  uint32_t v=seedv(1u,(uint32_t)lane);
  const int src=(lane+1)&31;
  long long t0,t1,t2,t3;
  t0=clock64();
  #pragma unroll 1
  for(int r=0;r<R;++r) v=__shfl_sync(0xffffffffu,v,src);
  t1=clock64();
  t2=clock64();
  #pragma unroll 1
  for(int r=0;r<3*R;++r) v=__shfl_sync(0xffffffffu,v,src);
  t3=clock64();
  sink[lane]=v;
  if(lane==0){ out[0]=(unsigned long long)(t1-t0); out[1]=(unsigned long long)(t3-t2); out[2]=0; }
}

template<int F>
__global__ void kVerifyFam(unsigned* fail) {
  __shared__ __align__(16) uint32_t s_tb[4];
  const int lane = threadIdx.x & 31;
  tm_alloc((uint32_t)__cvta_generic_to_shared(&s_tb[0]), NCOLS);
  tm_relinquish();
  __syncwarp();
  const uint32_t base=s_tb[0];
  constexpr int NR=Fam<F>::NREG, CS=Fam<F>::COLS;
  uint32_t f=0;
  for(int o=0;o<4;++o){
    uint32_t p[NR], r[NR];
    #pragma unroll
    for(int k=0;k<NR;++k) p[k]=seedv((uint32_t)(lane^ (o+1)), (uint32_t)(o*16+k+3));
    Fam<F>::st(base+(uint32_t)(o*CS), p); tm_wait_st();
    Fam<F>::ld(base+(uint32_t)(o*CS), r); tm_wait_ld();
    #pragma unroll
    for(int k=0;k<NR;++k) if(r[k]!=p[k]) f|=(1u<<o);
  }
  if(s_tb[0]!=0u) f|=0x100u;
  fail[lane]=f;
  __syncwarp();
  tm_dealloc(base, NCOLS);
}

typedef void (*KFn)(unsigned long long*, unsigned*, int);

struct Meas { double batch_med, batch_min, cv; int R; };
static Meas measure(KFn fn, unsigned long long* d_out, unsigned* d_sink, double minper) {
  int R=64;
  fn<<<1,32>>>(d_out,d_sink,R); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
  unsigned long long h[3]; CK(cudaMemcpy(h,d_out,3*sizeof(unsigned long long),cudaMemcpyDeviceToHost));
  double per=(double)(h[1]-h[0])/(2.0*R); if(per<minper) per=minper;
  R=(int)std::min(std::max((long)(1.0e6/per),1024L),8000000L);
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

struct DPoint { int d; KFn ld; KFn st; };
template<int F> static std::vector<DPoint> depthTable();
#define DP(F,D) DPoint{ D, (KFn)kLd<F,D>, (KFn)kSt<F,D> }
template<> std::vector<DPoint> depthTable<0>(){ return {DP(0,1),DP(0,2),DP(0,3),DP(0,4),DP(0,6),DP(0,8),DP(0,12),DP(0,16),DP(0,24),DP(0,32)}; }
template<> std::vector<DPoint> depthTable<1>(){ return {DP(1,1),DP(1,2),DP(1,3),DP(1,4),DP(1,6),DP(1,8),DP(1,12),DP(1,16),DP(1,24),DP(1,32)}; }
template<> std::vector<DPoint> depthTable<2>(){ return {DP(2,1),DP(2,2),DP(2,3),DP(2,4),DP(2,6),DP(2,8),DP(2,12),DP(2,16),DP(2,24)}; }
template<> std::vector<DPoint> depthTable<3>(){ return {DP(3,1),DP(3,2),DP(3,3),DP(3,4),DP(3,6),DP(3,8),DP(3,12),DP(3,16),DP(3,20),DP(3,24)}; }
template<> std::vector<DPoint> depthTable<4>(){ return {DP(4,1),DP(4,2),DP(4,3),DP(4,4),DP(4,6),DP(4,8),DP(4,12),DP(4,16),DP(4,24),DP(4,32)}; }

struct Fit { double issue_cyop, preknee_flat; int knee_d; };
static Fit fitIssue(const std::vector<int>& ds, const std::vector<double>& ts) {
  std::vector<double> marg;
  for(size_t i=0;i+1<ds.size();++i) marg.push_back((ts[i+1]-ts[i])/(ds[i+1]-ds[i]));
  std::vector<double> f2(marg.begin(), marg.begin()+std::min<size_t>(2,marg.size()));
  std::sort(f2.begin(),f2.end()); double s0=f2[f2.size()/2];
  int knee=-1; size_t ki=marg.size();
  for(size_t i=0;i<marg.size();++i) if(marg[i] > 1.5*s0 + 0.3){ knee=ds[i+1]; ki=i; break; }
  std::vector<double> post;
  if(knee>0){ for(size_t i=ki+1;i<marg.size();++i) post.push_back(marg[i]);
              if(post.empty()) post.push_back(marg[ki]); }
  else post=marg;
  std::sort(post.begin(),post.end());
  double cyop = post.empty()? (ts.back()/ds.back()) : post[post.size()/2];
  return { cyop, ts[0], knee };
}

static FILE* g_csv=nullptr;
static const char* gpu(){ const char* e=getenv("CUDA_VISIBLE_DEVICES"); return e?e:"?"; }
static void row(const char* fam,const char* op,const char* kind,int d,int sassf,
                double val,double aux,int R,double cv,const char* note){
  if(g_csv){ fprintf(g_csv,"%s,%s,%s,%d,%d,%.4f,%.4f,%d,%.2f,%s,%s\n",
             fam,op,kind,d,sassf,val,aux,R,cv,gpu(),note); fflush(g_csv);}
  printf("  %-9s %-2s %-14s d=%-2d sassf=%d : %9.4f  (aux %8.4f, R=%d, cv %.1f%%) %s\n",
         fam,op,kind,d,sassf,val,aux,R,cv,note);
}

template<int F> static void sweepFam(unsigned long long* d_out, unsigned* d_sink) {
  auto tbl=depthTable<F>();
  const char* fn=famName[F]; int sf=famSASSF[F];
  std::vector<int> ds; std::vector<double> tl,tsv;
  printf("-- %s ld issue sweep --\n",fn);
  for(auto&p:tbl){ Meas m=measure(p.ld,d_out,d_sink,0.25);
    printf("   ld d=%-2d batch=%.3f cy (%.3f/op)\n",p.d,m.batch_med,m.batch_med/p.d);
    ds.push_back(p.d); tl.push_back(m.batch_med); }
  Fit fl=fitIssue(ds,tl);
  { char nb[64]; snprintf(nb,64,"knee_d=%d,flat=%.2f",fl.knee_d,fl.preknee_flat);
    row(fn,"ld","issue_cyop",tbl.back().d,sf,fl.issue_cyop,fl.issue_cyop*128.0*sf,0,0,nb); }
  printf("-- %s st issue sweep --\n",fn);
  std::vector<double> ts;
  for(auto&p:tbl){ Meas m=measure(p.st,d_out,d_sink,0.5);
    printf("   st d=%-2d batch=%.3f cy (%.3f/op)\n",p.d,m.batch_med,m.batch_med/p.d);
    tsv.push_back(m.batch_med); }
  { std::vector<double> mg; for(size_t i=ds.size()>=4?ds.size()-4:0;i+1<ds.size();++i)
      mg.push_back((tsv[i+1]-tsv[i])/(ds[i+1]-ds[i]));
    std::sort(mg.begin(),mg.end()); double slope=mg[mg.size()/2];
    row(fn,"st","issue_cyop",ds.back(),sf,slope,slope*128.0*sf,0,0,"asymptotic marginal"); }
  { Meas m=measure((KFn)kSt<F,1>,d_out,d_sink,0.5);
    row(fn,"st","sync_drain",1,sf,m.batch_med,0,m.R,m.cv,"st;wait::st d=1"); }
  { Meas m=measure((KFn)kChainLd<F>,d_out,d_sink,1.0);
    row(fn,"ld","sync_chain",1,sf,m.batch_med,0,m.R,m.cv,"dep chain addr=base+v[0]"); }
  { Meas mf1=measure((KFn)kStFence<F,1,1>,d_out,d_sink,0.5);
    Meas mu1=measure((KFn)kStFence<F,1,0>,d_out,d_sink,0.25);
    row(fn,"st","fence_tax_d1",1,sf,mf1.batch_med-mu1.batch_med,mu1.batch_med,mf1.R,mf1.cv,"fenced-unfenced d1"); }
  { Meas mf8=measure((KFn)kStFence<F,8,1>,d_out,d_sink,0.5);
    Meas mu8=measure((KFn)kStFence<F,8,0>,d_out,d_sink,0.25);
    row(fn,"st","fence_tax_d8",8,sf,mf8.batch_med-mu8.batch_med,mu8.batch_med,mf8.R,mf8.cv,"fenced-unfenced d8 batch"); }
}

int main(int argc,char** argv){
  const char* mode = argc>1?argv[1]:"sweep";
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p,0));
  printf("=== ldst_latency (%s) on %s, %d SMs, CUDA_VISIBLE_DEVICES=%s ===\n",
         mode,p.name,p.multiProcessorCount,gpu());
  unsigned long long* d_out; unsigned* d_sink;
  CK(cudaMalloc(&d_out,8*sizeof(unsigned long long)));
  CK(cudaMalloc(&d_sink,64*sizeof(unsigned)));
  { unsigned one=1u; CK(cudaMemcpy(&d_sink[63],&one,4,cudaMemcpyHostToDevice)); }

  if(!strcmp(mode,"verify")){
    unsigned* d_f; CK(cudaMalloc(&d_f,32*4));
    int bad=0;
    #define VF(F) { for(int t=0;t<3;++t){ kVerifyFam<F><<<1,32>>>(d_f); CK(cudaDeviceSynchronize()); CK(cudaGetLastError()); \
      unsigned hf[32],any=0; CK(cudaMemcpy(hf,d_f,32*4,cudaMemcpyDeviceToHost)); for(int i=0;i<32;++i) any|=hf[i]; \
      printf("verify %-9s run %d: fail=0x%x\n",famName[F],t,any); if(any) bad=1; } }
    VF(0) VF(1) VF(2) VF(3) VF(4)
    printf(bad?"VERIFY FAIL\n":"VERIFY PASS (5 families, 3 runs each, round-trip bit-exact, base 0x0)\n");
    return bad;
  }

  if(!strcmp(mode,"sweep")){
    const char* csvp=argc>2?argv[2]:nullptr;
    if(csvp){ bool ex=false; FILE* t=fopen(csvp,"r"); if(t){ex=true;fclose(t);}
      g_csv=fopen(csvp,"a"); if(!ex) fprintf(g_csv,"family,op,kind,d,sassf,value_cy,aux,R,cv_pct,gpu,note\n"); }
    sweepFam<0>(d_out,d_sink); sweepFam<1>(d_out,d_sink); sweepFam<2>(d_out,d_sink);
    sweepFam<3>(d_out,d_sink); sweepFam<4>(d_out,d_sink);
    printf("-- LDS comparison --\n");
    { std::vector<int> ds={1,2,4,8,16,32}; std::vector<double> tv;
      KFn li[6]={(KFn)kLdsIssue<1>,(KFn)kLdsIssue<2>,(KFn)kLdsIssue<4>,(KFn)kLdsIssue<8>,(KFn)kLdsIssue<16>,(KFn)kLdsIssue<32>};
      for(int i=0;i<6;++i){ Meas m=measure(li[i],d_out,d_sink,0.25); printf("   lds d=%-2d batch=%.3f\n",ds[i],m.batch_med); tv.push_back(m.batch_med);}
      Fit f=fitIssue(ds,tv); row("LDS","ld","issue_cyop",32,1,f.issue_cyop,tv.back(),0,0,"D disjoint ping-pong LDS chains (count-valid); marginal=issue rate");
      Meas mc=measure((KFn)kLdsChain,d_out,d_sink,1.0); row("LDS","ld","sync_chain",1,1,mc.batch_med,0,mc.R,mc.cv,"ptr-chase anchor24"); }
    printf("-- SHFL comparison --\n");
    { std::vector<int> ds={1,2,4,8,16,32}; std::vector<double> tv;
      KFn si[6]={(KFn)kShflIssue<1>,(KFn)kShflIssue<2>,(KFn)kShflIssue<4>,(KFn)kShflIssue<8>,(KFn)kShflIssue<16>,(KFn)kShflIssue<32>};
      for(int i=0;i<6;++i){ Meas m=measure(si[i],d_out,d_sink,0.25); printf("   shfl d=%-2d batch=%.3f\n",ds[i],m.batch_med); tv.push_back(m.batch_med);}
      Fit f=fitIssue(ds,tv); row("SHFL","xu","issue_cyop",32,1,f.issue_cyop,0,0,0,"shfl.sync.idx");
      Meas mc=measure((KFn)kShflChain,d_out,d_sink,1.0); row("SHFL","xu","sync_chain",1,1,mc.batch_med,0,mc.R,mc.cv,"rot1 anchor27.9"); }
    if(g_csv) fclose(g_csv);
    return 0;
  }

  if(!strcmp(mode,"count")){
    if(argc<7){ fprintf(stderr,"count <fam> <op> <kind> <d> <R>\n"); return 1; }
    const char* fs=argv[2]; int op=!strcmp(argv[3],"st"); const char* kind=argv[4];
    int d=atoi(argv[5]), R=atoi(argv[6]);
    #define LDK(F,D) if(d==D){ if(!strcmp(kind,"chain")) kChainLd<F><<<1,32>>>(d_out,d_sink,R); else kLd<F,D><<<1,32>>>(d_out,d_sink,R); }
    #define STK(F,D) if(d==D){ if(!strcmp(kind,"drain")) kSt<F,1><<<1,32>>>(d_out,d_sink,R); \
                       else if(!strcmp(kind,"fence1")) kStFence<F,D,1><<<1,32>>>(d_out,d_sink,R); \
                       else if(!strcmp(kind,"fence0")) kStFence<F,D,0><<<1,32>>>(d_out,d_sink,R); \
                       else kSt<F,D><<<1,32>>>(d_out,d_sink,R); }
    #define ALLD(F) { LDK(F,1)LDK(F,2)LDK(F,3)LDK(F,4)LDK(F,6)LDK(F,8)LDK(F,12)LDK(F,16)LDK(F,24)LDK(F,32) }
    #define ALLS(F) { STK(F,1)STK(F,2)STK(F,3)STK(F,4)STK(F,6)STK(F,8)STK(F,12)STK(F,16)STK(F,24)STK(F,32) }
    int fam = (!strcmp(fs,"0"))?0:(!strcmp(fs,"1"))?1:(!strcmp(fs,"2"))?2:(!strcmp(fs,"3"))?3:(!strcmp(fs,"4"))?4:-1;
    if(fam>=0){
      if(!op){ if(fam==0)ALLD(0) else if(fam==1)ALLD(1) else if(fam==2)ALLD(2) else if(fam==3)ALLD(3) else ALLD(4) }
      else   { if(fam==0)ALLS(0) else if(fam==1)ALLS(1) else if(fam==2)ALLS(2) else if(fam==3)ALLS(3) else ALLS(4) }
    } else if(!strcmp(fs,"lds")){
      if(!strcmp(kind,"chain")) kLdsChain<<<1,32>>>(d_out,d_sink,R);
      else { if(d==1)kLdsIssue<1><<<1,32>>>(d_out,d_sink,R); else if(d==2)kLdsIssue<2><<<1,32>>>(d_out,d_sink,R);
             else if(d==4)kLdsIssue<4><<<1,32>>>(d_out,d_sink,R); else if(d==8)kLdsIssue<8><<<1,32>>>(d_out,d_sink,R);
             else if(d==16)kLdsIssue<16><<<1,32>>>(d_out,d_sink,R); else kLdsIssue<32><<<1,32>>>(d_out,d_sink,R); }
    } else if(!strcmp(fs,"shfl")){
      if(!strcmp(kind,"chain")) kShflChain<<<1,32>>>(d_out,d_sink,R);
      else { if(d==1)kShflIssue<1><<<1,32>>>(d_out,d_sink,R); else if(d==2)kShflIssue<2><<<1,32>>>(d_out,d_sink,R);
             else if(d==4)kShflIssue<4><<<1,32>>>(d_out,d_sink,R); else if(d==8)kShflIssue<8><<<1,32>>>(d_out,d_sink,R);
             else if(d==16)kShflIssue<16><<<1,32>>>(d_out,d_sink,R); else kShflIssue<32><<<1,32>>>(d_out,d_sink,R); }
    }
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    return 0;
  }
  fprintf(stderr,"unknown mode %s\n",mode); return 1;
}
