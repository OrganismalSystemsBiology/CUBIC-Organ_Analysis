# Implementation notes — Steps 8–11

Reorganized from the original lung w8-05 2048-pixel notebook and modules.

## Setup
Create an isolated Python environment and install `pip install -r requirements.txt`. Use package versions compatible with your Python and CUDA environment. Launch Jupyter from the repository root. Edit `configs/lung_2048.json` before running.

Raw layout: `data/lung/{FW,RV}/<y-folder>/<tile-folder>/<numeric-z>.bin`. Each plane is 2048 × 2048 uint16, with 0.65 × 0.65 × 2.5 µm sampling. The original margins are 124 pixels per side (nominal tile stride 1800 pixels). Orientation flags and boundary index 400 are from the notebook output; adjust for new specimens.

## Workflow
1. `notebooks/01_Image_stitching.ipynb`: orientation QC, within-view NCC, rigid FW/RV registration, inter-view NCC, match QC and downsampled reconstruction. Inspect matching images and exclusion list before reconstruction.
2. `notebooks/02_Nuclear_detection.ipynb`: GPU candidate extraction and classification.
3. `notebooks/03_Cell_coordinate_merging.ipynb`: requires HDoG binary records and trusted classifier outputs, plus `param_merge.json`, `param_classify.json` and the FW/RV HDoG JSON referenced by the merge file. Use the same density resolution as Step 8.

Outputs include `check/shift_FW.npy`, `check/shift_RV.npy`, `Transform_large_original.mat`, `check/FW_RV_stitching_data_np.npy`, `norm_stitching_img_50um.tif`, and after point merging `all_points_um.npy` (3 × N, XYZ in µm) and `density_img_50um.tif` (ZYX).

## Stitching parameters
The workflow uses 100 consecutive reference planes centered on each view boundary, with a ±25-slice search and median aggregation of matches with NCC > 0.9. This is per-plane NCC rather than joint 3D NCC. Use a fresh output directory for Step 8 to avoid mixing match files. Reconstruction and cell-density resolution are 50 µm isotropic, controlled by `reconstruction_voxel_size_um` in the JSON. The original point-merging notebook uses tile (3,3) as a Z reference; check that this reference is appropriate for the specimen.

## Step 9(A): nuclear detection
Run `notebooks/02_Nuclear_detection.ipynb` before coordinate merging. The configs in `configs/hdog` retain the original signed axes, affine matrices, 74-pixel candidate margins, and HDoG parameters. The stitching config keeps its distinct 124-pixel margin and 400-slice boundary. These are different stages and were not harmonized. Paths are relative to repository root. Adjust GPU IDs to your hardware.

The new archive contains the original 2048 target and launcher. However, `HDoG3D_main_2048.cpp` calls `saveFeatureVector`, which writes blobness and zero, not raw mean/background. A separate target `HDoG3D_main_2048_contrast` adapts the supplied `HDoG3D_main2304_sub.cpp` to `utils_2048.h` (the supplied headers differ in default dimensions and raw-image reader dimensions; feature writers are identical). It calls `saveFeatureVector_P0`, which writes h_sum_region and local background. Confirm that the executable produces the expected raw-signal and background fields before classification. Do not use original 2048 output as contrast records.

Build from `cuda/build` using `cmake -DCUBIC_ROOT=/absolute/path/to/CUBIC-informatics ..` and `cmake --build . --target HDoG3D_main_2048_contrast`. Original CUDA 9/Pascal settings are retained in part; common/inc, cub-1.8.0 and nlohmann dependencies must be supplied from the matching checkout.

The classifier retains the manual log-feature inequality (6, 1, 2) and raw contrast >15. Outputs are per-stack structured Boolean PKL masks compatible with Step 9 coordinate merging, plus per-view counts and a QC plot. Counts before deduplication are not final organ cell counts. The earlier plotting/count-only cells used the linear rule alone; this version consistently uses both conditions as in the original saved masks. `02b_Detection_accuracy.ipynb` reproduces count-based TPR, PPV and F1 with three replicates and population SD; the included CSV is synthetic only. Original count CSVs and centroid matching criteria are not supplied.

## Step 9(B): IBA1-positive cell detection
Run `notebooks/04_Immunopositive_cell_detection.ipynb` after exporting the positive-class probability TIFF from ilastik. Use aligned raw and probability ZYX volumes. The classifier project is not supplied. Default spacing is 10 µm isotropic per manuscript; the supplied legacy notebook used (6.5, 6.5, 10) µm, so verify metadata. This simplified whole-volume implementation uses 6-connected components, excludes objects of <=2 voxels, and splits >64 voxel objects by raw intensity peaks with minimum distance 4 voxels. Peak detection replaces the incomplete legacy parallel implementation. Large volumes require sufficient RAM. XYZ CSV coordinates are in µm; intensity is the raw value at the detected position, not the legacy object mean.

## Step 10 — Atlas registration
Run `notebooks/05_Atlas_registration.ipynb` from the repository root or notebooks directory. Install ANTs CLI (original: 2.1.0) and place `antsRegistration` and `antsApplyTransformsToPoints` on PATH. Use pre-oriented TIFFs at 50 µm for adult organs or 100 µm for P0. For lung/liver repeat per lobe; use whole organ for heart/kidney and whole body for P0. Slicer segmentation and initial rotation are manual; apply identical geometry changes to the points before transformation. Keep full image extent and origin when exporting lobes. The supplied lung notebook used 100 µm registration images; 50 µm here follows the manuscript. The P0 source references an intermediate male00077 and final male00333 atlas; a second registration is needed if using that exact route. The notebook instead accepts a user-selected reference and does not reconstruct unavailable intermediate transformations. Original ANTs affine/SyN settings and inverse point transform order are retained. Atlas data are not bundled.


## Step 11 — Anatomical annotation and quantification

Run notebooks 06–08 in order as applicable. Provide the annotated reference atlas CSV (`x,y,z,region_id` in µm; the original `Atlas_X(um),Atlas_Y(um),Atlas_Z(um),ID` format is also accepted) and registered specimen CSVs. For notebook 06, edit `SAMPLE_CSV` for each specimen; place the resulting files in `example_data/annotated` for notebook 07. Input paths are examples, not bundled experimental data. Coordinates must share a common atlas origin and orientation. The optional atlas construction uses axis-aligned ZYX segmentation TIFFs; check the physical origin and label integrity after grayscale closing (size 5). For a pre-annotated atlas, skip this operation. Region 0 denotes background or unmatched points; distances and match flags are saved separately. The 160 µm search cutoff is the original lung setting; adjust it for other specimens. For non-atlas specimens, total count is simply the number of rows in the final deduplicated cell coordinate file.

Regional analysis reports counts, ratios to reference nuclei and optionally density if actual regional specimen volumes (mm³) are supplied to `regional_counts`. The figure notebook produces example plots for Fig. 5a,c–e with specimen-level inputs. Voxel-wise analysis uses a 50 µm grid, a 5³ local sum, the original coarse dispersion grid (0.001–2), likelihood-based BIC, and BH FDR across the mask. Regional testing defaults to the fine 0.001 grid. All-zero voxels receive p=1 as specified in the protocol; failed fits are flagged and conservatively assigned p=1. Signed maps use q<0.05 (as specified in the manuscript, rather than the original notebook's 0.01 visualization threshold). Red indicates increases and blue decreases. Fig. 5b output is a 2D slice and 3D TIFF map, not the exact original 3D rendering. Biological data and original figure styling are not included.
