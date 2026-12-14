#ifndef HDOG_UTILS_H
#define HDOG_UTILS_H

#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <iostream>
#include "stdio.h"
#include <json.hpp>

using json = nlohmann::json;



namespace param {
  struct SigmaDoG {
    float small_xy;
    float small_z;
    float large_xy;
    float large_z;
  };
  struct RadiusNorm {
    int large_xy;
    int large_z;
    int small_xy;
    int small_z;
  };
  void to_json(json& j, const SigmaDoG& p) {
    j = json{{"xy_small", p.small_xy},
             {"z_small", p.small_z},
             {"xy_large", p.large_xy},
             {"z_large", p.large_z}};
  }
  void from_json(const json& j, SigmaDoG& p) {
    j.at("xy_small").get_to(p.small_xy);
    j.at("z_small").get_to(p.small_z);
    j.at("xy_large").get_to(p.large_xy);
    j.at("z_large").get_to(p.large_z);
  }
  void to_json(json& j, const RadiusNorm& p) {
    j = json{{"xy_large", p.large_xy},
             {"z_large", p.large_z}};
  }
  void from_json(const json& j, RadiusNorm& p) {
    j.at("xy_large").get_to(p.large_xy);
    j.at("z_large").get_to(p.large_z);
  }
}

/*  Parameters */
struct Parameters {
  // GPU Device ID
  int devID;
  bool verbose = false;

  // size [pixel]
  int width = 2048;
  int height = 2048;
  int depth = 32;
  int image_size; // = width * height * depth
  int image_size2D; // = width*height
  // cub_tmp_size_factor = 8.001
  // assertion fail if this is smaller than required
  float cub_tmp_size_factor = 8.001;
  size_t cub_tmp_bytes; // = image_size * cub_tmp_size_factor

  // margin [pixel]
  int left_margin = 74;
  int right_margin = 74;
  int top_margin = 74;
  int bottom_margin = 74;
  int depth_margin; // automatically determined
  int extra_depth_margin = 3;

  // scale [um/pixel] nagative value to flip the direction
  float scale_x = 1.0;
  float scale_y = 1.0;
  float scale_z = 1.0;

  // algorithm parameters
  float gamma_n = 1.0;
  param::SigmaDoG sigma_dog;
  param::RadiusNorm radius_norm;
  unsigned short min_intensity_skip = 1000;
  unsigned short min_intensity_truncate = 1000;
  bool is_ave_mode = false;

  // threshold to reduce result filesize
  unsigned short min_size = 0;

  // stacks
  int n_stack;
  std::vector<std::vector<std::string> > list_src_path;
  std::vector<int> list_stack_length;
  std::vector<std::string> list_dst_path;
  std::vector<std::string> list_csv_path;

  // parameter search
  int n_search;
  std::vector<param::RadiusNorm> list_radius_norm;
  std::vector<param::SigmaDoG> list_sigma_dog;
};

void loadParamFile(const std::string fname, Parameters &p) {
  std::ifstream param_file(fname);
  if(!param_file.is_open()) {
    std::cout << "Unable to open file." << std::endl;
    exit(2);
  }
  json j;
  param_file >> j;
  j.at("devID").get_to(p.devID);
  try {
    j.at("verbose").get_to(p.verbose);
  } catch(nlohmann::detail::out_of_range) {
    // nothing
  }

  json j_image = j.at("input_image_info");
  j_image.at("width").get_to(p.width);
  j_image.at("height").get_to(p.height);
  j_image.at("left_margin").get_to(p.left_margin);
  j_image.at("right_margin").get_to(p.right_margin);
  j_image.at("top_margin").get_to(p.top_margin);
  j_image.at("bottom_margin").get_to(p.bottom_margin);

  json j_coord = j.at("coordinate_info");
  j_coord.at("scale_x").get_to(p.scale_x);
  j_coord.at("scale_y").get_to(p.scale_y);
  j_coord.at("scale_z").get_to(p.scale_z);

  json j_param = j.at("HDoG_param");
  j_param.at("depth").get_to(p.depth);
  p.image_size = p.width * p.height * p.depth;
  p.image_size2D = p.width * p.height;
  j_param.at("extra_depth_margin").get_to(p.extra_depth_margin);
  try {
    j.at("cub_tmp_size_factor").get_to(p.cub_tmp_size_factor);
  } catch(nlohmann::detail::out_of_range) {
    // nothing
  }
  p.cub_tmp_bytes = p.image_size * p.cub_tmp_size_factor;

  try {
    j_param.at("min_intensity_skip").get_to(p.min_intensity_skip);
  } catch(nlohmann::detail::out_of_range) {
    // nothing
  }
  std::cout << "min_intensity_skip:" << p.min_intensity_skip << std::endl;

  j_param.at("radius_norm").get_to(p.radius_norm);
  j_param.at("min_intensity").get_to(p.min_intensity_truncate);
  std::cout << "min_intensity:" << p.min_intensity_truncate << std::endl;

  j_param.at("gamma_n").get_to(p.gamma_n);
  j_param.at("sigma_dog").get_to(p.sigma_dog);

  j_param.at("min_size").get_to(p.min_size);
  std::cout << "min_size:" << p.min_size << std::endl;

  try {
    j.at("is_ave_mode").get_to(p.is_ave_mode);
  } catch(nlohmann::detail::out_of_range) {
    // nothing
  }

  json j_stacks = j.at("stacks");
  p.n_stack = j_stacks.size();
  for (json::iterator j_st = j_stacks.begin(); j_st != j_stacks.end(); ++j_st) {
    json j_src = j_st->at("src_paths");
    p.list_stack_length.push_back(j_src.size());
    p.list_src_path.emplace_back();
    j_src.get_to(p.list_src_path.back());
    p.list_dst_path.push_back(j_st->at("dst_path").get<std::string>());
    p.list_csv_path.push_back(j_st->at("csv_path").get<std::string>());
  }

  try {
    json j_search = j.at("parameter_search");
    p.n_search = j_search.size();
    for (json::iterator j_s = j_search.begin(); j_s != j_search.end(); ++j_s) {
      // radius norm
      try {
        json j_search_norm = j_s->at("radius_norm");
        p.list_radius_norm.push_back(j_search_norm.get<param::RadiusNorm>());
      } catch(nlohmann::detail::out_of_range) {
        p.list_radius_norm.push_back(p.radius_norm);
      }
      // sigma dog
      try {
        json j_search_dog = j_s->at("sigma_dog");
        p.list_sigma_dog.push_back(j_search_dog.get<param::SigmaDoG>());
      } catch(nlohmann::detail::out_of_range) {
        p.list_sigma_dog.push_back(p.sigma_dog);
      }
    }
  } catch(nlohmann::detail::out_of_range) {
    p.n_search = 0;
  }

  return;
}


/* Binary Images */
void loadImage(const std::string fname, unsigned short *h_img, const int image_size2D, const int width, const int height) {
  FILE *f;
 
 //std:: cout<< fname<<"\n";
 

 f = fopen(fname.c_str(), "rb");
  if (f == NULL) {
    std::cout << "Unable to open " << fname << std::endl;
    exit(2);
  }
  unsigned short *Ptr = h_img;
  for (int i = 0; i < 2048; ++i)
  {
	fread(Ptr, sizeof(unsigned short), 2048, f);
	fseek(f, 24, SEEK_CUR);

	Ptr += 2048;
  }
  fclose(f);
}





template<typename T>
void saveImage(const T* img_result, const std::string fname, const long long size, const std::string mode="wb") {
  //std::cout << "saveImage(" << fname << ")" << std::endl;
  FILE *f;
  if ((f = fopen(fname.c_str(), mode.c_str())) == NULL) {
    std::cout << "Unable to open " << fname << std::endl;
    exit(2);
  }
  fwrite((char *)img_result, sizeof(T), size, f);
  fclose(f);
}



/*  Feature Vector */
struct FeatureVector_cfos{
    float centroid_x;
    float centroid_y;
    float centroid_z;
    float structureness;
    float blobness;
    float signal_average;
    float background_average;
    float min_intensity;
    int nucl_idx;
    unsigned short size;
    unsigned short cfos_vissel;
  };

void saveFeatureVector_cfos(
    int *h_nucl_centroid,
    float *h_uniform_vissel, 
    int *h_labels,
    int *h_labels_region,
    float *h_uniform,
    float *h_sum_region,
    float *h_grid_region,
    float *h_erosion_region,
    float *h_eigen_region,
    unsigned short *h_size_region,
    const std::string fname, int num_regions,
    int depth, int z0, const Parameters &p,
    const std::string mode="wb", float min_maxnorm=0
) {
    std::cout << "saveFeatureVector(" << fname << "," << num_regions << "," << depth << "," << z0 << "," << mode << ")" << std::endl;

    FILE *f;
    if((f = fopen(fname.c_str(), mode.c_str())) == NULL) {
        std::cout << "Unable to open " << fname << std::endl;
        exit(2);
    }

    //featurevector
    int count = 0;
      
    for(int i = 1; i < num_regions; i++) { // skip background(i=0)
        float centroid_x = h_grid_region[i];
        float centroid_y = h_grid_region[p.image_size+i];
        float centroid_z = h_grid_region[2*p.image_size+i];
        //std::cout << centroid_x << "," << centroid_y << "," << centroid_z << std::endl;
        // margins
        if (centroid_z < p.depth_margin || centroid_z >= depth-p.depth_margin) continue;
        if (centroid_x < p.left_margin || centroid_x >= p.width-p.right_margin) continue;
        if (centroid_y < p.top_margin || centroid_y >= p.height-p.bottom_margin) continue;
        // threshold
        if (h_size_region[i] < p.min_size) continue;
        if (h_nucl_centroid[i]<0) continue;
        int index_clip = 0;

        // 9*31*31 clipping
        float clip_uniform_img[9*31*31];
        for(int zzz =-4; zzz<=4;zzz++){
            for(int yyy =-15; yyy<=15;yyy++){
                for(int xxx =-15; xxx<=15;xxx++){
                    index_clip = (zzz+4)*31*31 + (yyy+15)*31 + (xxx+15);
                    clip_uniform_img[index_clip] = h_uniform_vissel[((int)centroid_z+zzz)*2048*2048 + ((int)centroid_y+yyy)*2048 + ((int)centroid_x+xxx)];
                    }
            }
        }
        

        //threshold
        float Umax=0;
        for(int t=4*31*31; t<5*31*31; t++){
            Umax = std::max(Umax,clip_uniform_img[t]);
        }
        
        float Umean=0;
        for(int t=4*31*31; t<5*31*31; t++){
            Umean = Umean+clip_uniform_img[t];
        }
        Umean = Umean/(31*31);
        
        float threshold = (2*Umax + Umean)/3;
        //std::cout << "threshold" << threshold << "threshold" << Umax << "threshold" << Umean << std::endl;
        
        //nichi
        int nichi_img[9*31*31];
        for(int zzz =0; zzz<=8;zzz++){
            for(int yyy =0; yyy<=30;yyy++){
                for(int xxx =0; xxx<=30;xxx++){
                    if (clip_uniform_img[zzz*31*31 +yyy*31 +xxx] > threshold){
                        nichi_img[zzz*31*31 +yyy*31 +xxx] = 1;
                    }
                    if (clip_uniform_img[zzz*31*31 +yyy*31 +xxx] <= threshold){
                        nichi_img[zzz*31*31 +yyy*31 +xxx] = 0;
                    }
                        
                }
            }
        }
        
        int S[9*17] = {};
        int k =0;
        for (int i=0; i<9; i++){
            for (int j=1; j<17; j++){
                k = 16-j;
                for(int yyy =k; yyy<31-k; yyy++){
                    for(int xxx =k; xxx<31-k; xxx++){
                        S[i*17 + j] = S[i*17 + j] + nichi_img[i*31*31 +yyy*31 +xxx];
                    }
                }
            }
            for (int j=16; j>0; j = j-1){
                S[i*17 + j] = S[i*17 + j] - S[i*17 + j-1];
            }
        }

        for (int i=0; i<9; i++){
            S[i*17] = 1;
        }

        int RP = 200;
        int LP = 200;

        if ((S[4*17+1]+S[4*17+2]+S[4*17+3]+S[4*17+4]+S[4*17+5]) != 0){
            for (int i=2; i<=14; i++){
                if (S[4*17+i] ==0){
                    RP = 100;
                    LP = 100;
                    break;
                }
            }
        }

        if (RP==100){
            if (S[5*17+1] == 0){
                RP = 1;
            }
            if (S[5*17+1] != 0){
                for (int i=2; i<=13; i++){
                    if (S[5*17+i] ==0){
                        RP = i;
                        break;
                    }
                }
            }
        }

        for (int p=6; p<9; p++){
            if ((RP<=13) && (RP>=2)){
                if(S[p*17+RP] != 0){
                    RP = 100;
                }
                for (int i=RP-1; i>=0; i =i-1){
                    if(S[p*17+i]!=0){
                        RP = i+1;
                        break;
                    }
                }

            }
        }

        if (LP==100){
            if (S[5*17+1] == 0){
                LP = 1;
            }
            if (S[5*17+1] != 0){
                for (int i=2; i<=13; i++){
                    if (S[5*17+i] ==0){
                        LP = i;
                        break;
                    }
                }
            }
        }

        for (int p=6; p<9; p++){
            if ((LP<=13) && (LP>=2)){
                if(S[p*17+LP] != 0){
                    LP = 100;
                }
                for (int i=LP-1; i>=0; i =i-1){
                    if(S[p*17+i]!=0){
                        LP = i+1;
                        break;
                    }
                }

            }
        }

        unsigned short cfos_vissel =0;
        cfos_vissel = RP * LP;
        
        
        // save binary FeatureVector struct
        FeatureVector_cfos fv = {
            centroid_x,
            centroid_y,
            centroid_z+z0,
            h_eigen_region[i],
            h_eigen_region[p.image_size+i],
            h_sum_region[i],
            h_uniform[((int)centroid_z*p.height + (int)centroid_y)*p.width + (int)centroid_x],
            h_erosion_region[i],
            h_nucl_centroid[i],
            h_size_region[i],
            cfos_vissel,
        };
        count++;
        fwrite(&fv, sizeof(FeatureVector_cfos), 1, f);
    }
    std::cout << "saved count:" << count << "*" << sizeof(FeatureVector_cfos) << "=" << count*sizeof(FeatureVector_cfos) << std::endl;
    fclose(f);
}

    


// split_comma(for csv loading)
inline std::vector<std::string> split_comma(const std::string &src, const char *delim = ",") {
	std::vector<std::string> vec;
	std::string::size_type len = src.length();
	for (std::string::size_type i = 0, n; i < len; i = n + 1) {
		n = src.find_first_of(delim, i);
		if (n == std::string::npos) {
			n = len;
		}
		vec.push_back(src.substr(i, n - i));
	}
	return vec;
}



//struct for csv loading
struct xyz
{
	int nu_x;
	int nu_y; 
	int nu_z; 
	int nu_ID; 
 
};

//loading csv
std::vector<xyz> save_csv(const std::string fname){
    xyz centroid;
    char buffer[100];
    FILE *stream; //streamというFILE型のポインタを定義
    std::vector<xyz> nu_centroids; //最終的に欲しいcsvのデータが入ったvector
    stream = fopen(fname.c_str(), "r");//fname(csvファイル名のポインタ)に入っているデータをstreamの構造体に格納
    if (stream==NULL){
        std::cout << "Unable to open csv file"<<std::endl;
    }

    //fgetsで一行ずつ格納していく、fgets出来なくなったらwhileループを抜け出す
    while (fgets(buffer, 100, stream) != NULL) {
        std::vector<std::string> vbuf = split_comma(buffer);
        centroid.nu_z = stoi(vbuf[0]);
        centroid.nu_y = stoi(vbuf[1]);
        centroid.nu_x = stoi(vbuf[2]);
        centroid.nu_ID = stoi(vbuf[6]);
        nu_centroids.push_back(centroid);
    }
    fclose(stream);
    return nu_centroids;
} 


#endif