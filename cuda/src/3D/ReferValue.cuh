#ifndef REFER_VALUE_CUH
#define REFER_VALUE_CUH

void ReferValue(float *d_uniform_region, float *d_uniform,
                unsigned short *d_erosion_region, unsigned short *d_erosion_tmp2,
                float *d_grid_reg,int num_regions,
                int w, int h, int d);

#endif
