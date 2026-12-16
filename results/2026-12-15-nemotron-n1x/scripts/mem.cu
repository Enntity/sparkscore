// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cstdio>
__global__ void readbw(const uint4* x, unsigned* y,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  unsigned v=0;
  for(int p=i;p<n;p+=gridDim.x*blockDim.x){uint4 a=x[p];v^=a.x^a.y^a.z^a.w;}
  y[i]=v;
}
int main() {
 cudaDeviceProp prop;cudaGetDeviceProperties(&prop,0);size_t f,t;cudaMemGetInfo(&f,&t);
 printf("%s sm%d%d %d SM free %lu total %lu\n",prop.name,prop.major,prop.minor,prop.multiProcessorCount,f,t);
 const int n=1<<26;
 uint4 *x; unsigned *y;
 if(cudaMalloc(&x,n*16)!=cudaSuccess||cudaMalloc(&y,1024*256*4)!=cudaSuccess)return 2;
 cudaMemset(x,92,n*16); cudaEvent_t s,e;cudaEventCreate(&s);cudaEventCreate(&e);
 for(int j=0;j<8;j++){
 cudaEventRecord(s);
 for(int i=0;i<16;i++)readbw<<<1024,256>>>(x,y,n);
 cudaEventRecord(e);if(cudaEventSynchronize(e)!=cudaSuccess)return 3;
 float m;cudaEventElapsedTime(&m,s,e);
 printf("%.2f GB/s\n",double(n)*16*16/m/1e6);
 }
}
