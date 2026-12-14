#include <cuda_runtime.h>
#include <helper_functions.h>
#include <helper_cuda.h>
#include <iostream>
#include <string>
#include <chrono>
#include "DoG3DFilter.cuh"
#include "Hessian3DFilter_element.cuh"
#include "CCL3D.cuh"
#include "Erosion3DFilter.cuh"
#include "RegionalFeatures.cuh"
#include "Eigenvalues.cuh"
#include "NormalizeFilter.cuh"
#include "short2float3DFilter.cuh"
#include "ReferValue.cuh"
#include "utils_cfos.h"
#include <stdio.h>

Parameters p;
int uniform_xy = 15;
int uniform_z = 4;
int uniform_xy_vissel =5;
int uniform_z_vissel =1;

// host memory
unsigned short *h_img = NULL;//original img
float *h_uniform = NULL;//avarage of backgound
float *h_uniform_vissel = NULL;//vissel delete
float *h_sum_region = NULL;//average of signal
float *h_grid_region = NULL;//coordinate of centroid
float *h_erosion_region = NULL;//minum intensity around centroids
int *h_labels = NULL;//debug only
int *h_labels_region = NULL;//debug only
unsigned short *h_size_region = NULL;
float *h_eigen_region = NULL;//structureness blobness
unsigned short *h_erosion_tmp2 = NULL;//for debug
int h_num_regions;//number of coodinate

// device memory
char *d_hessian_pd = NULL;
unsigned short *d_img = NULL;
float *d_norm = NULL;
float *d_hessian = NULL;
float *d_hessian_tmp = NULL;
int *d_labels = NULL;
int *d_labels_tmp = NULL;
int *d_labels_region = NULL;
unsigned short *d_size_region = NULL;
float *d_eigen_region = NULL;
void *d_cub_tmp = NULL;//cub libraryに必要なメモリー
unsigned short *d_erosion_tmp2 = NULL;
int* d_num_regions = NULL;//配列ではなくて数値


// recycled device memory
unsigned short *d_erosion_dilation_tmp1 = NULL;//NormalizeFilter
unsigned short *d_dilation_tmp2 = NULL;//NormalizeFilter
float *d_erosion_l = NULL;//NormalizeFilter
float *d_dilation_l = NULL;//NormalizeFilter
float *d_norm_tmp = NULL;//NormalizeFilter
float *d_temp1 = NULL;//DoG3DFilter
float *d_temp2 = NULL;//DoG3DFilter
float *d_dog = NULL;//DoG3DFilter,HessianPositiveDefiniteWithElement
float *d_hessian_region = NULL;//HessianFeatures, Eigenvalues
float *d_uniform = NULL;//UniformFilter,RegionalSizeAndCentroid_cfos
float *d_uniform_vissel = NULL;//vissel delete
float *d_grid = NULL;//RegionalSizeAndCentroid_cfos
float *d_grid_region = NULL;//RegionalSizeAndCentroid_cfos
//float *d_uniform_region = NULL;//RegionalSizeAndCentroid_cfos
float *d_erosion_region = NULL;//RegionalSizeAndCentroid_cfos
float *d_grid_tmp = NULL;//RegionalSizeAndCentroid_cfos
float *d_img_float = NULL;
float *d_sum_region = NULL;

void initializeGPU() {
  // cuda device init
  cudaDeviceProp deviceProp;
  deviceProp.major = 0;
  deviceProp.minor = 0;
  cudaSetDevice(p.devID);
  checkCudaErrors(cudaGetDeviceProperties(&deviceProp, p.devID));
  //checkCudaErrors(cudaSetDeviceFlags(cudaDeviceMapHost));

  printf("CUDA device [%s] has %d Multi-Processors, Compute %d.%d\n",
         deviceProp.name, deviceProp.multiProcessorCount, deviceProp.major, deviceProp.minor);
  cudaFree(0); // to measure cudaMalloc correctly

  // allocating page-locked host memory
  // h_img: WriteCombined is fast for host->device only
  checkCudaErrors(cudaHostAlloc(&h_img, p.image_size*sizeof(unsigned short), cudaHostAllocWriteCombined));
  checkCudaErrors(cudaHostAlloc(&h_uniform, p.image_size*sizeof(float), 0)); 
  checkCudaErrors(cudaHostAlloc(&h_uniform_vissel, p.image_size*sizeof(float), 0)); 
  checkCudaErrors(cudaHostAlloc(&h_sum_region, p.image_size*sizeof(float), 0));
  checkCudaErrors(cudaHostAlloc(&h_grid_region, 3*p.image_size*sizeof(float), 0));    
  checkCudaErrors(cudaHostAlloc(&h_erosion_region, p.image_size*sizeof(float), 0));   
  checkCudaErrors(cudaHostAlloc(&h_labels, p.image_size*sizeof(int), 0));
  checkCudaErrors(cudaHostAlloc(&h_labels_region, p.image_size*sizeof(int), 0));
  checkCudaErrors(cudaHostAlloc(&h_size_region, p.image_size*sizeof(unsigned short), 0));
  checkCudaErrors(cudaHostAlloc(&h_eigen_region, 2*p.image_size*sizeof(float), 0));    
  checkCudaErrors(cudaHostAlloc(&h_erosion_tmp2, p.image_size*sizeof(unsigned short), 0));
    
  // prepare device memory
  checkCudaErrors(cudaMalloc((void **)&d_img, (p.image_size*sizeof(unsigned short))));
  checkCudaErrors(cudaMalloc((void **)&d_norm, (p.image_size*sizeof(float))));
  checkCudaErrors(cudaMalloc((void **)&d_labels, (p.image_size*sizeof(int))));
  checkCudaErrors(cudaMalloc((void **)&d_labels_tmp, (p.image_size*sizeof(int))));
  checkCudaErrors(cudaMalloc((void **)&d_labels_region, (p.image_size*sizeof(int))));
  checkCudaErrors(cudaMalloc((void **)&d_hessian, (6*p.image_size*sizeof(float))));
  checkCudaErrors(cudaMalloc((void **)&d_hessian_pd, (p.image_size*sizeof(char))));
  checkCudaErrors(cudaMalloc((void **)&d_hessian_tmp, (p.image_size*sizeof(float))));
  checkCudaErrors(cudaMalloc((void **)&d_size_region, (p.image_size*sizeof(unsigned short))));
  checkCudaErrors(cudaMalloc((void **)&d_eigen_region, (2*p.image_size*sizeof(float))));
  checkCudaErrors(cudaMalloc((void **)&d_num_regions, sizeof(int)));
  checkCudaErrors(cudaMalloc((void **)&d_cub_tmp, p.cub_tmp_bytes));
  checkCudaErrors(cudaMalloc((void **)&d_erosion_tmp2, (p.image_size*sizeof(unsigned short))));
    
  // recycle device memory
  d_erosion_dilation_tmp1 = reinterpret_cast<unsigned short*>(d_hessian);
  d_dilation_tmp2 = d_erosion_dilation_tmp1 + p.image_size;//unsigned shortの足し算
  d_erosion_l = d_hessian + p.image_size;//floatの足し算（unsigned shortの足し算の二倍進んでいる）
  d_dilation_l = d_erosion_l + p.image_size;
  d_norm_tmp = d_hessian_tmp;
  d_temp1 = d_hessian;
  d_temp2 = d_temp1 + p.image_size;
  d_dog = reinterpret_cast<float*>(d_labels_tmp);
  d_hessian_region = d_hessian;
  d_uniform = d_norm;
  d_grid = d_hessian;
  d_grid_region = d_hessian + p.image_size;
  d_erosion_region = d_hessian + 4*p.image_size;
  d_uniform_vissel = d_hessian + 5*p.image_size;
  d_grid_tmp = d_hessian_tmp;
  d_img_float = d_norm;
  d_sum_region = d_hessian;
}

void finalizeGPU() {
  checkCudaErrors(cudaFree(d_img));
  checkCudaErrors(cudaFree(d_norm));
  checkCudaErrors(cudaFree(d_labels));
  checkCudaErrors(cudaFree(d_labels_tmp));
  checkCudaErrors(cudaFree(d_labels_region));
  checkCudaErrors(cudaFree(d_hessian));
  checkCudaErrors(cudaFree(d_hessian_pd));
  checkCudaErrors(cudaFree(d_hessian_tmp));
  checkCudaErrors(cudaFree(d_size_region));
  checkCudaErrors(cudaFree(d_eigen_region));
  checkCudaErrors(cudaFree(d_num_regions));
  checkCudaErrors(cudaFree(d_cub_tmp));
  checkCudaErrors(cudaFree(d_erosion_tmp2));
  checkCudaErrors(cudaFreeHost(h_img));
  checkCudaErrors(cudaFreeHost(h_uniform));
  checkCudaErrors(cudaFreeHost(h_uniform_vissel));
  checkCudaErrors(cudaFreeHost(h_sum_region));
  checkCudaErrors(cudaFreeHost(h_grid_region));
  checkCudaErrors(cudaFreeHost(h_erosion_region));    
  checkCudaErrors(cudaFreeHost(h_labels));
  checkCudaErrors(cudaFreeHost(h_labels_region));
  checkCudaErrors(cudaFreeHost(h_size_region));
  checkCudaErrors(cudaFreeHost(h_eigen_region));
  checkCudaErrors(cudaFreeHost(h_erosion_tmp2)); 
}


void processSubstack(const int i_stack, const int z0, std::vector<xyz>& nucl_centroids) {
  std::chrono::system_clock::time_point  start, end;
  double elapsed;

  int depth = std::min(p.depth, p.list_stack_length[i_stack]-z0);
  int image_size = p.image_size2D * depth;
  bool is_last = depth != p.depth;
  std::string* list_src_path = &(p.list_src_path[i_stack])[z0];

  std::cout << "----------" << std::endl;
  std::cout << "processSubstack(z0=" << z0 << ", depth=" << depth << ")" << std::endl;
  std::cout << "\tfirst_src_path: " << list_src_path[0] << std::endl;
  std::cout << "\tlast_src_path: " << list_src_path[depth-1] << std::endl;

  if(depth == 0) {
    std::cout << "No img provided for processSubstack()!" << std::endl;
    return;
  }

    
    
    
//   start = std::chrono::system_clock::now(); 
//   //laod csv to host memory  
//   std::cout << "\tcsv_path: " << p.list_csv_path[i_stack] << std::endl;
//   const std::string  fname_csv = p.list_csv_path[i_stack];
//   std::vector<xyz> nucl_centroids = save_csv(fname_csv);
    
//   end = std::chrono::system_clock::now();
//   elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end-start).count();
//   std::cout << "loadcsv took " << elapsed << "msec" << std::endl;   
    
    
    
    
    
 
  start = std::chrono::system_clock::now(); 
  // load images to host memory
  for(int i=0; i < depth; i++) {
    loadImage(list_src_path[i], &h_img[i*p.image_size2D], p.image_size2D,p.width,p.height);
  }
  end = std::chrono::system_clock::now();
  elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end-start).count();
  std::cout << "loadImage took " << elapsed << "msec" << std::endl;

  start = std::chrono::system_clock::now();
  // copy images to device
  checkCudaErrors(cudaMemcpyAsync((unsigned short *)d_img, (unsigned short *)h_img,
                                  image_size*sizeof(unsigned short), cudaMemcpyHostToDevice));
  // zero-fill if substack is not full
  if(depth < p.depth)
    checkCudaErrors(cudaMemsetAsync((unsigned short *)&d_img[image_size], 0,
                                    (p.image_size-image_size)*sizeof(unsigned short)));

  // launch kernels
  Normalize3DFilter_cfos(d_img, d_norm, d_erosion_dilation_tmp1, d_erosion_tmp2, d_dilation_tmp2, 
                         d_erosion_l, d_dilation_l,
                         p.min_intensity_truncate, p.width, p.height, p.depth,
                         p.radius_norm.large_xy, p.radius_norm.large_z);       
    
  DoG3DFilter(d_norm, d_temp1, d_temp2, d_dog,
              p.width, p.height, p.depth, p.gamma_n);
  HessianPositiveDefiniteWithElement(d_hessian, d_hessian_pd,
                                     d_dog, d_hessian_tmp,
                                     p.width, p.height, p.depth);
  CCL(d_hessian_pd, d_labels, p.width, p.height, p.depth);

  HessianFeatures(d_labels, d_hessian,
                  d_labels_tmp, d_hessian_tmp,
                  d_labels_region, d_hessian_region,
                  d_cub_tmp, p.cub_tmp_bytes,
                  d_num_regions, p.width, p.height, p.depth);
  // get num_regions in host
  checkCudaErrors(cudaMemcpy(&h_num_regions, d_num_regions, sizeof(int), cudaMemcpyDeviceToHost));
  std::cout << "num_regions: " << h_num_regions << std::endl;

  Eigenvalues(d_hessian_region, d_eigen_region, h_num_regions, p.image_size);

  short2float3DFilter(d_img_float, d_erosion_tmp2, p.width, p.height, p.depth);

  MinNormalized(d_labels, d_img_float,d_labels_tmp, d_norm_tmp,
                d_labels_region, d_erosion_region,
                d_cub_tmp, p.cub_tmp_bytes,
                d_num_regions, p.width, p.height, p.depth);
 
    
  RegionalSizeAndCentroid(d_labels, d_grid,
                          d_labels_tmp, d_grid_tmp,
                          d_labels_region, d_size_region, d_grid_region,
                          d_cub_tmp, p.cub_tmp_bytes,
                          d_num_regions, h_num_regions,
                          p.width, p.height, p.depth);

  short2float3DFilter(d_img_float,d_img, p.width, p.height, p.depth);
    
  AverageNormalized(d_labels, d_img_float, d_labels_tmp, d_norm_tmp,
                    d_labels_region, d_sum_region,
                    d_size_region,
                    d_cub_tmp, p.cub_tmp_bytes,
                    d_num_regions, h_num_regions,p.width, p.height, p.depth);

  UniformLarge3DFilter(d_img, d_norm_tmp, d_uniform, p.width, p.height, p.depth, uniform_xy, uniform_z);
    
  UniformLarge3DFilter(d_img, d_norm_tmp, d_uniform_vissel, p.width, p.height, p.depth, uniform_xy_vissel, uniform_z_vissel);
    
    
    
  // download for debug
  checkCudaErrors(cudaMemcpyAsync((char *)h_erosion_tmp2, (char *)d_erosion_tmp2, p.image_size*sizeof(unsigned short), cudaMemcpyDeviceToHost));
  //後で消す
    

  // download for analysis 
  checkCudaErrors(cudaMemcpyAsync((char *)h_labels, (char *)d_labels, p.image_size*sizeof(int), cudaMemcpyDeviceToHost));
  checkCudaErrors(cudaMemcpyAsync((char *)h_labels_region, (char *)d_labels_region, h_num_regions*sizeof(int), cudaMemcpyDeviceToHost));
  checkCudaErrors(cudaMemcpyAsync((char *)h_uniform, (char *)d_uniform, p.image_size*sizeof(float), cudaMemcpyDeviceToHost));
  checkCudaErrors(cudaMemcpyAsync((char *)h_uniform_vissel, (char *)d_uniform_vissel, p.image_size*sizeof(float), cudaMemcpyDeviceToHost));
  checkCudaErrors(cudaMemcpyAsync((char *)h_sum_region, (char *)d_sum_region, h_num_regions*sizeof(float), cudaMemcpyDeviceToHost));
  
  for(int i = 0; i < 3; i++) {
    checkCudaErrors(cudaMemcpyAsync((char *)(h_grid_region+i*p.image_size), (char *)(d_grid_region+i*p.image_size), h_num_regions*sizeof(float), cudaMemcpyDeviceToHost));
  }
  
  checkCudaErrors(cudaMemcpyAsync((char *)h_erosion_region, (char *)d_erosion_region, h_num_regions*sizeof(float), cudaMemcpyDeviceToHost));  
  checkCudaErrors(cudaMemcpyAsync((char *)h_size_region, (char *)d_size_region, h_num_regions*sizeof(unsigned short), cudaMemcpyDeviceToHost));
    
  for(int i = 0; i < 2; i++) {
    checkCudaErrors(cudaMemcpyAsync((char *)(h_eigen_region+i*p.image_size), (char *)(d_eigen_region+i*p.image_size), h_num_regions*sizeof(float), cudaMemcpyDeviceToHost));
  }

  
  //barrier (without this, next substack kernel call would overlap!!)
  checkCudaErrors(cudaDeviceSynchronize());
  end = std::chrono::system_clock::now();
  elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end-start).count();
  std::cout << "GPU memcpy & kernel execution took " << elapsed << "msec" << std::endl;

//後で消す 
    //labelsを画像で保存
//   char num_char[1000];
//   std::sprintf(num_char, "/export2/Imaging/yoshida/AnalyzedData/circadian_cfos/WT_circadian/CircadianTest/cfos/labels/%08d.bin", z0);
//   std::cout<<"z0"<<z0<<std::endl;
    

//     std::cout<<num_char<<"////////////"<<std::endl;
//     std::cout<<p.image_size2D<<"////////////"<<std::endl;
//     std::cout<<p.image_size<<"////////////"<<std::endl;
//     std::cout<<h_labels[p.image_size2D*8]<<"////////////"<<std::endl;
    
    
// //ここからlabel画像保存-----------------------------------------------------------------------    
//     char num_char[1000];
//     for(int i = 0; i <16; i++) {
//         std::sprintf(num_char, "/export2/Imaging/yoshida/AnalyzedData/circadian_cfos/WT_circadian/CircadianTest/cfos/scn/labels/%08d.bin", z0+8+i);
//         std::cout<<"z"<<z0+8+i<<std::endl;
//         std::cout<<num_char<<"////////////"<<std::endl;
//         FILE *fp;
//         fp = fopen(num_char,"wb");
//         fwrite(h_labels+p.image_size2D*(8+i),sizeof(int),p.image_size2D,fp);
//         fclose(fp);
//     }
// //ここまでlabel画像保存----------------------------------------------------------------------- 
// //ここからh_uniform画像保存-----------------------------------------------------------------------    
//     char num_char1[1000];
//     for(int i = 0; i <16; i++) {
//         std::sprintf(num_char1, "/export2/Imaging/yoshida/AnalyzedData/circadian_cfos/WT_circadian/CircadianTest/cfos/scn/h_uniform/%08d.bin", z0+8+i);
//         std::cout<<"z"<<z0+8+i<<std::endl;
//         std::cout<<num_char1<<"////////////"<<std::endl;
//         FILE *fp1;
//         fp1 = fopen(num_char1,"wb");
//         fwrite(h_uniform+p.image_size2D*(8+i),sizeof(float),p.image_size2D,fp1);
//         fclose(fp1);
//     }
// //ここまでh_uniform画像保存-----------------------------------------------------------------------  
// //ここからh_uniform_vissel画像保存-----------------------------------------------------------------------    
//     char num_char2[1000];
//     for(int i = 0; i <16; i++) {
//         std::sprintf(num_char2, "/export2/Imaging/yoshida/AnalyzedData/circadian_cfos/WT_circadian/CircadianTest/cfos/scn/h_uniform_vissel/%08d.bin", z0+8+i);
//         std::cout<<"z"<<z0+8+i<<std::endl;
//         std::cout<<num_char2<<"////////////"<<std::endl;
//         FILE *fp2;
//         fp2 = fopen(num_char2,"wb");
//         fwrite(h_uniform_vissel+p.image_size2D*(8+i),sizeof(float),p.image_size2D,fp2);
//         fclose(fp2);
//     }
// //ここまでh_uniform_vissel画像保存-----------------------------------------------------------------------  
    
//   const char *dst_path1 = "/export2/Imaging/yoshida/AnalyzedData/circadian_cfos/Try_1-1/nu/result_img/FW/original.bin";
//     FILE *fp1;
//     fp1 = fopen(dst_path1,"wb");
//     fwrite(h_img,sizeof(unsigned short),p.image_size2D,fp1);
//     fclose(fp1);
  
//   const char *dst_path3 = "/export2/Imaging/yoshida/AnalyzedData/circadian_cfos/WT_circadian/CircadianTest/cfos/FW/pd.bin";
//     FILE *fp3;
//     fp3 = fopen(dst_path3,"wb");
//     fwrite(h_labels,sizeof(int),p.image_size2D,fp3);
//     fclose(fp3);
    
//   const char *dst_path2 = "/export2/Imaging/yoshida/AnalyzedData/circadian_cfos/Try_1-1/nu/result_img/FW/uniform.bin";
//     FILE *fp2;
//     fp2 = fopen(dst_path2,"wb");
//     fwrite(h_maxnorm_region ,sizeof(float),p.image_size2D,fp2);
//     fclose(fp2);
    
//   std::cout<<"h_size_region"<<(*h_size_region+32)<<"h_sum_region"<<(*h_sum_region+32)<<"/"<<(*h_sum_region+32)/(*h_size_region+32)<<std::endl;
//   std::cout<<"h_img_float"<<(*h_maxnorm_region+32)<<std::endl;
//   std::cout<<"h_img"<<(*h_img+32)<<std::endl;

//    for(int i = 0; i < 20; i++) {
//       std::cout<<"h_labels_region"<<h_labels_region[i]<<std::endl;
//    }

//後で消す    
    
    
    
    
  start = std::chrono::system_clock::now();
    
    //h_nucl_centroid
    int *h_nucl_centroid;
    h_nucl_centroid = (int*)malloc(sizeof(int)*h_num_regions);
    if (h_nucl_centroid == NULL) exit(0);
    for(int i=0; i<h_num_regions; i++){
        h_nucl_centroid[i]=-1;
    }
    
   int csv_lenth= nucl_centroids.size();
    std::cout<<"csv size"<<csv_lenth<<std::endl;
   for(int i =0; i<csv_lenth; i++){
       int cen_x = nucl_centroids[i].nu_x;
       int cen_y = nucl_centroids[i].nu_y;
       int cen_z = nucl_centroids[i].nu_z -z0;
       if (cen_z < 0 || cen_z >= p.depth) continue;
       //std::cout<<"cen_x"<<cen_x<<"cen_y"<<cen_y<<"cen_z"<<cen_z<<"p.depth"<<p.depth<<std::endl;
       //std::cout<<(cen_z*p.height + cen_y)*p.width + cen_x<<"p.image_size"<<p.image_size<<std::endl;
       int cfos_idx = h_labels[(cen_z*p.height + cen_y)*p.width + cen_x];
       if(cfos_idx !=0){
           for(int j = 0; j<h_num_regions; j++){
               if(h_labels_region[j] == cfos_idx){
                    h_nucl_centroid[j] = nucl_centroids[i].nu_ID;
                    //std::cout<<"//"<<i<<"::"<< h_nucl_centroid[j]<<std::endl;
               }
           }
       }
   }
   
  float ppp=10000;
  saveFeatureVector_cfos(h_nucl_centroid,
                         h_uniform_vissel,
                         h_labels,
                         h_labels_region,
                         h_uniform,
                         h_sum_region,
                         h_grid_region,
                         h_erosion_region,
                         h_eigen_region,
                         h_size_region,
                         p.list_dst_path[i_stack],
                         h_num_regions, depth, z0, p, "ab",ppp);
   free(h_nucl_centroid);

    
  if(!is_last) {
    // middle of the stack
    std::cout << "[save] middle of the stack : "
              << z0 + p.depth_margin << " - " << z0 + depth - p.depth_margin - 1
              << " (" << depth - 2*p.depth_margin << ")" << std::endl;
    //saveImage(h_labels+p.depth_margin*p.image_size2D, dst_path, p.image_size2D*(depth-2*p.depth_margin), "ab");
  } else {
    // end of the stack
    std::cout << "[save] end of the stack : "
              << z0 + p.depth_margin << " - " << z0 + depth - 1
              << " (" << depth - p.depth_margin << ")" << std::endl;
    //saveImage(h_labels+p.depth_margin*p.image_size2D, dst_path, p.image_size2D*(depth-p.depth_margin), "ab");
  }
  end = std::chrono::system_clock::now();
  elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end-start).count();
  std::cout << "saveImage took " << elapsed << "msec" << std::endl;

}


int main(int argc, char** argv) {
  std::chrono::system_clock::time_point  start, end;
  double elapsed;

  if( argc != 2 ) {
    std::cout << "Usage:" << std::endl;
    std::cout << argv[0] << " PARAM_FILE" << std::endl;
    exit(2);
  }

  loadParamFile(argv[1], p);
  std::cout << "number of stacks: " << p.n_stack << std::endl;

  start = std::chrono::system_clock::now();
  initializeGPU(); // GPU device ID
  end = std::chrono::system_clock::now();
  elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end-start).count();
  std::cout << "Initialization took " << elapsed << "msec" << std::endl;

  // create DoG kernel, and set depth_margin
  int radius_dog = initGaussian3DKernel(p.sigma_dog.small_xy,
                                        p.sigma_dog.small_z,
                                        p.sigma_dog.large_xy,
                                        p.sigma_dog.large_z);
  p.depth_margin = radius_dog + p.extra_depth_margin;
  std::cout << "depth_margin: " <<p.depth_margin << std::endl;
  std::cout << "sigma_xy1: " << p.sigma_dog.small_xy << "\t"
            << "sigma_z1: "  << p.sigma_dog.small_z << "\t"
            << "sigma_xy2: " << p.sigma_dog.large_xy << "\t"
            << "sigma_z2: "  << p.sigma_dog.large_z << std::endl;
  std::cout << "radius_large_xy: " << p.radius_norm.large_xy << "\t"
            << "radius_large_z: "  << p.radius_norm.large_z <<  std::endl;
  std::cout << "depth_margin: " << p.depth_margin << std::endl;

  for(int i_stack = 0; i_stack < p.n_stack; i_stack++) {
    std::cout << "-----------------------------------------------------------------" << std::endl;
    if (remove(p.list_dst_path[i_stack].c_str()) == 0) {
      // because result is written in append mode, the file is removed beforehand
      std::cout << "removed previous result" << std::endl;
    } else {
      std::cout << "newly create result" << std::endl;
    }

    
    //laod csv to host memory  
    start = std::chrono::system_clock::now(); 
    std::cout << "\tcsv_path: " << p.list_csv_path[i_stack] << std::endl;
    const std::string  fname_csv = p.list_csv_path[i_stack];
    std::vector<xyz> nucl_centroids = save_csv(fname_csv);
    end = std::chrono::system_clock::now();
    elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end-start).count();
    std::cout << "loadcsv took " << elapsed << "msec" << std::endl;  
      
      
    // one stack(`length` images) is partitioned into many substacks.
    // substacks(`depth` images) have overlap with neighboring substacks.
    // for each substack, images [0,depth-1] are used, but regions whose
    // centroid_z is in [0,margin-1] or [depth-margin,depth-1] is discarded.
    // Thus, effective z range is [margin,depth-margin-1].
    // For substacks at the end of stack, end margin is not discarded.
    for(int z0 = 0;
        z0 < p.list_stack_length[i_stack] - p.depth_margin;
        z0 += (p.depth-2*p.depth_margin)) {
      // index z0 indicate the top of substack in stack-wide coordinate
      processSubstack(i_stack, z0,nucl_centroids);
    }
  }

  finalizeGPU();
  return 0;
}
