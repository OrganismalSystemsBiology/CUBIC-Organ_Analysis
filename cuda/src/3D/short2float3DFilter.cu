/*
 /* 
  *short2float3DFilter.cu
  */

#include <assert.h>
#include <cuda_runtime.h>
#include <helper_functions.h>
#include <helper_cuda.h>
#include "short2float3DFilter.cuh"
#include <stdio.h>



#define BLOCKDIM_X 8
#define BLOCKDIM_Y 8
#define BLOCKDIM_Z 8


__global__ void short2float3DKernel(float *d_dst, unsigned short *d_src,int w, int h, int d){
  const int baseX = blockIdx.x * BLOCKDIM_X + threadIdx.x;
  const int baseY = blockIdx.y * BLOCKDIM_Y + threadIdx.y;
  const int baseZ = blockIdx.z * BLOCKDIM_Z + threadIdx.z;

  const int idx = (baseZ * h + baseY) * w + baseX;
  d_dst[idx] = (float)d_src[idx];
  
}

void short2float3D(float *d_dst, unsigned short *d_src,int w, int h, int d ) {
  assert(w % (BLOCKDIM_X) == 0);
  assert(h % (BLOCKDIM_Y) == 0);
  assert(d % (BLOCKDIM_Z) == 0);
  dim3 blocks(w / (BLOCKDIM_X), h/(BLOCKDIM_Y), d / (BLOCKDIM_Z));
  dim3 threads(BLOCKDIM_X, BLOCKDIM_Y, BLOCKDIM_Z);
  
  short2float3DKernel<<<blocks, threads>>>(d_dst, d_src, w,h,d);
  getLastCudaError("short2float3DKernel() execution failed\n");
  //checkCudaErrors(cudaDeviceSynchronize());
}




void short2float3DFilter(float *d_result,unsigned short *d_img, int w, int h, int d) {
  short2float3D(d_result, d_img,w, h, d );
}


