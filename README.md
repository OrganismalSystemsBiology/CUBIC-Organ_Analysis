# CUBIC-OrganAnalysis

Computational workflows accompanying **ADVANCED CUBIC tissue clearing and imaging protocols for whole-body cell profiling** (Nature Protocols manuscript).

This repository provides notebooks for whole-organ and neonatal whole-body cell profiling (Steps 8–11). The original exMOVIE hardware and control software (Step 7) are referenced below.

## System requirements

The original analysis workstation runs CentOS 7.5.1804, Python 3.6.8, GCC 4.8.5, CMake 2.8.12, CUDA 9.0.176, NVIDIA driver 390.141, and ANTs 2.1.0-g78931. It has four NVIDIA GeForce GTX 1080 Ti GPUs (11 GB each) and 256 GB RAM. Python package versions observed in that environment are listed in `requirements.txt`, including ANTsPy 0.2.9. The protocol also uses ilastik 1.4.0.post1 and 3D Slicer 5.8.1. CUDA and ANTs CLI startup were confirmed on the original workstation; this is not an end-to-end test of the reorganized package. The CPU-only lung demo can be attempted on a Linux workstation with 4 CPU threads and 8 GB RAM (suggested starting configuration).

## Installation

On a Linux workstation, create an isolated Python environment and install the dependencies:

```bash
git clone https://github.com/OrganismalSystemsBiology/CUBIC-OrganAnalysis.git
cd CUBIC-OrganAnalysis
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Adjust these example paths to your installation.
export PATH=/usr/local/cuda-9.0/bin:/usr/local/ants-2.1.0-redhat:$PATH
export ANTSPATH=/usr/local/ants-2.1.0-redhat/
jupyter notebook
```

The dependency list records versions observed in the original environment; a clean installation has not been tested. The manuscript reports Python 3.6.8, CUDA 9.0, ANTs 2.1.0 and other legacy software; use a compatible environment for the GPU code. ANTs CLI (`antsRegistration`, `antsApplyTransformsToPoints`), ilastik and 3D Slicer are separate installations. See [implementation notes](docs/implementation_notes.md) for GPU build instructions and technical details.

Typical installation time: approximately 10–30 minutes for Python packages and a prebuilt ANTs installation on a standard workstation with broadband internet (estimate; CUDA compilation is separate and may take longer).

## Demo: lung seg001 atlas registration

Open [00_Lung_seg001_ANTs_demo.ipynb](notebooks/00_Lung_seg001_ANTs_demo.ipynb) and run the cells in order. The bundled experimental data contain 1,000,000 sampled XYZ cell coordinates (µm), a density TIFF used as the fixed reference, and the orientation memo. The fixed reference is the seg001 atlas density image at native 50 µm spacing. The notebook uses it without resampling, generates a moving density image at 50 µm from the pre-oriented points, performs affine and SyN registration and maps the sampled coordinates. No GPU or raw image stacks are required. Verify the orientation and registration overlays before interpreting results.

Expected outputs in `results/lung_seg001_demo/`: density TIFFs, fixed/moving NIfTI images, ANTs transforms, registered image, overlay PNG and `registered_seg001_points_um.npy` (1,000,000 XYZ coordinates). Allow approximately 5–30 minutes for registration as an initial planning estimate; runtime depends on hardware and convergence and is not a measured benchmark. The notebook reports elapsed time for registration and point transformation.

For your own data, replace the points, reference TIFF and orientation settings. Repeat for each lung lobe if needed.

## Workflow

| Protocol step | Notebook | Purpose |
|---|---|---|
| 8 | [01_Image_stitching](notebooks/01_Image_stitching.ipynb) | FW/RV stitching, rigid alignment, reconstruction |
| 9(A) | [02_Nuclear_detection](notebooks/02_Nuclear_detection.ipynb) | GPU HDoG and classification |
| 9(A) | [02b_Detection_accuracy](notebooks/02b_Detection_accuracy.ipynb) | TPR, PPV and F1 from manual counts |
| 9(A) | [03_Cell_coordinate_merging](notebooks/03_Cell_coordinate_merging.ipynb) | Coordinate merging, overlap removal, density image |
| 9(B) | [04_Immunopositive_cell_detection](notebooks/04_Immunopositive_cell_detection.ipynb) | IBA1-positive cell extraction from ilastik probabilities |
| 10 | [05_Atlas_registration](notebooks/05_Atlas_registration.ipynb) | Affine/SyN registration and point transformation |
| 11(ii–iii) | [06_Anatomical_annotation](notebooks/06_Anatomical_annotation.ipynb) | Nearest atlas cell label transfer |
| 11(iv) | [07_Regional_quantification](notebooks/07_Regional_quantification.ipynb) | Counts, ratios, regional statistics and example Fig. 5a,c–e plots |
| 11(v) | [08_Voxelwise_analysis](notebooks/08_Voxelwise_analysis.ipynb) | Negative binomial GLM, FDR and example Fig. 5b maps |

### High-resolution nuclear profiling

Edit `configs/lung_2048.json` and `configs/hdog/*.json` for the raw data and GPU IDs. Raw data use `data/lung/{FW,RV}/<y-folder>/<tile-folder>/<numeric-z>.bin`, 2048 × 2048 uint16 planes, 0.65 × 0.65 × 2.5 µm sampling. Run notebooks 01, 02, 03; notebook 02b is for accuracy assessment. Inspect orientation and stitching quality before merging coordinates. NCC uses 100 consecutive reference Z planes per view, searching ±25 slices at each plane and aggregating accepted displacements by their median (not joint 3D NCC). Reconstruction and density output use 50 µm isotropic voxels for the adult lung example. Use a fresh output directory for each run.

GPU-accelerated nuclear detection uses the HDoG method described in the original CUBIC workflow. For 2048 × 2048 images, build the `HDoG3D_main_2048_contrast` target to generate the features required by the contrast classifier. See [implementation notes](docs/implementation_notes.md) for build instructions and output-format verification. The CUBIC-informatics source dependencies are available at https://github.com/lsb-riken/CUBIC-informatics.

### Low-resolution immunopositive-cell profiling

Train an ilastik pixel classifier on representative images and export the positive-class probability volume. Run notebook 04 with aligned raw and probability TIFFs. Default probability threshold 0.7, large-object threshold 64 voxels and minimum peak distance 4 voxels. The ilastik project is not bundled. The nominal voxel size is 10 µm isotropic; verify the acquisition metadata.

### Atlas registration and quantification

Use 50 µm adult organ images or 100 µm neonatal whole-body images. Segment lung/liver lobes using 3D Slicer, and pre-orient sample images and their point coordinates consistently before notebook 05. For lung/liver repeat per lobe and combine registered coordinates in the common atlas frame. Notebook 05 accepts a pre-oriented 3×N NPY (or Nx3 NPY / XYZ CSV) and outputs registered Nx3 coordinates and `moved.csv`. Set the input paths for each specimen in notebooks 06–08. Do not use untransformed points with a rotated image. See [input/output guide](docs/data_format.md).

For specimens without an atlas, report total deduplicated cell counts; regional density requires measured sample volumes. Voxel-wise analysis uses 50 µm bins, a 5³ window, negative binomial GLM, BIC-based dispersion selection and BH FDR.

## Microscope control software and hardware (Step 7)

The exMOVIE microscope control software and 3D CAD files are available in the original [WholeOrganAtlas repository](https://github.com/OrganismalSystemsBiology/WholeOrganAtlas):

- Microscope control software: `exMOVIE Software/`
- CAD file: `exMOVIE_microscopy.step`
- Archived version: https://doi.org/10.5281/zenodo.18028197

These resources are maintained in the original repository and are not duplicated here.

## Data availability

Reference atlas data: https://whole.cfosdb.systems-based-medicine.org/whole_body/ . Experimental raw volumes, full atlas datasets and trained ilastik projects are not bundled. The accuracy CSV is synthetic; the lung demo contains sampled experimental coordinates and a supplied reference density TIFF. See [example data](example_data/README.md).

## Citation

Yoshida, S. Y. et al. Whole-organ and whole-body 3D atlases enable cellome-wide profiling. *Cell* (2026). https://doi.org/10.1016/j.cell.2025.12.057.

Please also cite the associated Nature Protocols article when published. See `CITATION.cff` for citation information.

## License

The proposed Non-Commercial Research License permits non-commercial research and educational use, modification and redistribution under the same license terms. Commercial use and any use by commercial entities, including research use, require prior written permission from the copyright holders. Demo datasets are subject to separate non-commercial research terms in [DATA_LICENSE](DATA_LICENSE.md). Third-party code remains subject to its original license terms; see [third-party notices](docs/third_party_notices.md).

These terms are subject to rights-holder approval before public distribution. See [LICENSE](LICENSE).
