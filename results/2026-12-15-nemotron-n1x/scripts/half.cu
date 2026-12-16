// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#define SAFE(e) do { int rc=(int)(e); if (rc) {fprintf(stderr,"%s failed %d\n", #e, rc);return 1;} }while(0)
__global__ void fill(__half* x,unsigned seed){
  unsigned i=threadIdx.x+blockIdx.x*blockDim.x;
  unsigned t=(i^seed)*2654435761u;
  t^=t>>16;t*=0x7feb352du;t^=t>>15;
  x[i]=__float2half_rn(int(t)*0x1p-31f);
}
int main(int argc,char**argv) {
  constexpr int n=8192;
  int seconds=argc>1?atoi(argv[1]):18;
  if(seconds<1||seconds>90) return 2;
  __half *x,*y,*z;
  size_t len=2ull*n*n;
  SAFE(cudaMalloc(&x,len)); SAFE(cudaMalloc(&y,len)); SAFE(cudaMalloc(&z,len));
  fill<<<n*n/256,256>>>(x,123); fill<<<n*n/256,256>>>(y,879); SAFE(cudaGetLastError());
  cublasHandle_t h;SAFE(cublasCreate(&h)); __half one=__float2half(1),zero=__float2half(0);
  cudaEvent_t start,stop; SAFE(cudaEventCreate(&start)); SAFE(cudaEventCreate(&stop));
  float elapsed=0;
  for(int i=0;i<10000&&elapsed<seconds*1000;i++){
    SAFE(cudaEventRecord(start));
    for(int j=0;j<16;j++) {
      SAFE(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,&one,x,CUDA_R_16F,n,y,CUDA_R_16F,n,&zero,z,CUDA_R_16F,n,CUBLAS_COMPUTE_16F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    SAFE(cudaEventRecord(stop)); SAFE(cudaEventSynchronize(stop));
    float ms; SAFE(cudaEventElapsedTime(&ms,start,stop)); elapsed+=ms;
    printf("%.3f,%.2f\n",elapsed/1000,32.*n*n*n/ms/1.e9);fflush(stdout);
  }
}
