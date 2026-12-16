// SPDX-License-Identifier: Apache-2.0
// Saturated dense projection reference with SparkScore's Lt kernels.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include "kernels_sparkscore.hpp"
using namespace glitter::sparkscore;
#define CHECK(call) do { auto rc=(call); if(rc!=cudaSuccess){fprintf(stderr,"%s %s\n",#call,cudaGetErrorString(rc));exit(1);} }while(0)
__global__ void init(unsigned* p, int seed, bool fp4){
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  unsigned v=(i^seed)*0x9e3779b9u;
  v=(v^(v>>16))*0x7feb352dU;
  v^=v>>15;
  p[i]=fp4?v:(v&0xbfbfbfbfu);
}
int main(){
  constexpr int n=8192, bytes=n*n;
  unsigned *x,*w,*scales,*y;
  float *one,fp=1;
  cudaStream_t s;
  CHECK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
  CHECK(cudaMalloc(&x,bytes)); CHECK(cudaMalloc(&w,bytes)); CHECK(cudaMalloc(&scales,bytes/16));
  CHECK(cudaMalloc(&y,bytes*2)); CHECK(cudaMalloc(&one,sizeof(float)));
  CHECK(cudaMemsetAsync(scales,0x38,bytes/16,s));
  CHECK(cudaMemcpyAsync(one,&fp,sizeof(float),cudaMemcpyHostToDevice,s));
  cudaEvent_t a,b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
  for(int pass=0;pass<4;++pass){
    bool fp4=!(pass%2);
    init<<<bytes/1024,256,0,s>>>(x,999,fp4);init<<<bytes/1024,256,0,s>>>(w,78,fp4);
    auto gemm=[&](){
      bool ok=fp4?launch_cublaslt_nvfp4_gemm(x,scales,w,scales,1,y,n,n,n,s,4):
             launch_cublaslt_fp8_gemm(x,w,one,one,1,y,n,n,n,s,4);
      if(!ok) exit(2);
    };
    gemm(); CHECK(cudaStreamSynchronize(s));
    float elapsed=0;
    for(int i=0;i<500 && elapsed<10500;++i){
      CHECK(cudaEventRecord(a,s));
      for(int j=0;j<32;++j)gemm();
      CHECK(cudaEventRecord(b,s));CHECK(cudaEventSynchronize(b));
      float ms; CHECK(cudaEventElapsedTime(&ms,a,b)); elapsed+=ms;
      printf("%d,%d,%.5f,%.3f\n",pass,fp4?4:8,elapsed/1e3,64.*n*n*n/ms/1e9);fflush(stdout);
    }
  }
}
