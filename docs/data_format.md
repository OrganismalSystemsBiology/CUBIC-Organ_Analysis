# Input/output handoff

Use micrometres for point coordinates and ZYX for image arrays, unless a legacy binary format explicitly specifies local voxel units. NPY coordinate layout from notebook 03 is 3×N; notebook 05 outputs Nx3. CSVs use x,y,z (or X,Y,Z as in IBA1 output). All image and point origins, orientations and spacing must agree.

| Stage | Input | Output / next stage |
|---|---|---|
| 01 | raw FW/RV bin planes, lung config | outputs/lung/check/ shifts and transforms; norm_stitching_img_50um.tif |
| 02 | raw planes, HDoG configs | outputs/lung_hdog/candidate/{FW,RV} binary records and classify/{FW,RV} PKL masks |
| 03 | 01 transforms, 02 masks and candidates | outputs/lung/all_points_um.npy (3×N), density_img_50um.tif |
| 04 | aligned raw and positive probability TIFF | outputs/iba1_cells.csv (X,Y,Z,Intensity) |
| 05 | reference TIFF, pre-oriented sample TIFF, pre-oriented points | results/registration/lung/seg001/moved.csv, atlas_points_um.npy |
| 06 | registered CSV, atlas CSV (x,y,z,region_id) | results/step11/*_annotated.csv |
| 07 | annotated CSVs, atlas CSV, specimen group mapping | regional counts, optional tests and plots |
| 08 | registered CSVs, matching group labels, atlas mask TIFF | signed log10 q map and other TIFF maps |

Paths in notebooks are illustrative; change them to your own inputs. In particular, manually segment lobes and apply identical orientation transforms to images and points before 05. Set `SAMPLE_CSV` in 06 to the relevant 05 output; copy or point 07 to annotated outputs, using separate names for biological specimens. In 08 use registered coordinates rather than raw local coordinates. Record the group mapping and grid origin for every analysis.
