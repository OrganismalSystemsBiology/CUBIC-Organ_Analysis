/*
 /* 
  *ReferValue.cu
  */

#include <assert.h>
#include <cuda_runtime.h>
#include <helper_functions.h>
#include <helper_cuda.h>
#include "ReferValue.cuh"
#include <stdio.h>




__global__ void ReferValueGPUKernel(float *d_uniform_region, float *d_uniform,
                                    unsigned short *d_erosion_region, unsigned short *d_erosion_tmp2,
                                    float *d_grid_reg, int w, int h, int d ){
    int image_size =w*h*d;  
    const int idx = blockIdx.x;
    int cent_x = (int)d_grid_reg[idx];
    int cent_y = (int)d_grid_reg[image_size + idx];
    int cent_z = (int)d_grid_reg[2*image_size + idx];
    d_uniform_region[idx] = d_uniform[(cent_z*h + cent_y)*w + cent_x];
    d_erosion_region[idx] = d_erosion_tmp2[(cent_z*h + cent_y)*w + cent_x];
}

void  ReferValueGPU(float *d_uniform_region, float *d_uniform,
                unsigned short *d_erosion_region, unsigned short *d_erosion_tmp2,
                float *d_grid_reg,int num_regions,
                int w, int h, int d ){
  dim3 blocks(num_regions, 1, 1);
  dim3 threads(1,1,1);
  
  ReferValueGPUKernel<<<blocks, threads>>>(d_uniform_region, d_uniform, d_erosion_region, d_erosion_tmp2,
                                                  d_grid_reg, w, h, d );
  getLastCudaError("Error: ReferValueGPUKernel() kernel execution FAILED!");
  checkCudaErrors(cudaDeviceSynchronize());
}




void ReferValue(float *d_uniform_region, float *d_uniform,
                unsigned short *d_erosion_region, unsigned short *d_erosion_tmp2,
                float *d_grid_reg,int num_regions,
                int w, int h, int d){
  ReferValueGPU(d_uniform_region, d_uniform, d_erosion_region, d_erosion_tmp2,
                  d_grid_reg, num_regions, w, h, d );
}