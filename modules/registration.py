"""Affine + SyN registration using the original ANTs command-line settings."""
import os
import subprocess
from pathlib import Path
import numpy as np
import nibabel as nib
import tifffile
import pandas as pd
from scipy.ndimage import binary_erosion


def tif_to_nifti(source, destination, voxel_um, erode_skin=False):
    """Convert ZYX TIFF to XYZ NIfTI; positive XYZ corresponds to ANTs LPS."""
    image = tifffile.imread(source)
    if image.ndim != 3 or voxel_um <= 0:
        raise ValueError("Expected a 3D image and positive voxel spacing")
    if erode_skin:
        image = image * binary_erosion(image > 0, structure=np.ones((5, 5, 5)))
    affine = np.diag([-voxel_um, -voxel_um, voxel_um, 1.0])
    nii = nib.Nifti1Image(image.transpose(2, 1, 0), affine)
    nii.set_qform(affine, code=2)
    nii.set_sform(affine, code=2)
    # ANTs coordinates are treated numerically as micrometres throughout.
    nib.save(nii, str(destination))
    return Path(destination)


def register(fixed, moving, output_dir, threads=8, ants_bin=None):
    """Register a pre-oriented sample image to the reference image."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    fixed, moving = str(Path(fixed).resolve()), str(Path(moving).resolve())
    prefix = str(output_dir / "F2M_")
    exe = str(Path(ants_bin) / "antsRegistration") if ants_bin else "antsRegistration"
    env = dict(os.environ, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=str(threads))
    cmd = [exe, "-d", "3", "--initial-moving-transform", f"[{fixed},{moving},1]",
           "--interpolation", "Linear", "--use-histogram-matching", "0",
           "--winsorize-image-intensities", "[0.05,1.0]", "--float", "0",
           "--output", f"[{prefix},{prefix}Warped.nii.gz,{prefix}InvWarped.nii.gz]",
           "--transform", "Affine[0.1]", "--metric", f"MI[{fixed},{moving},1,128,Regular,0.5]",
           "--convergence", "[10000x10000x10000,1e-5,15]", "--shrink-factors", "8x4x2",
           "--smoothing-sigmas", "3x2x1vox", "--transform", "SyN[0.1,3.0,0.0]",
           "--metric", f"CC[{fixed},{moving},1,4]", "--convergence", "[500x500x500x50,1e-6,10]",
           "--shrink-factors", "8x4x2x1", "--smoothing-sigmas", "3x2x1x0vox"]
    subprocess.run(cmd, env=env, check=True)
    return output_dir / "F2M_Warped.nii.gz"


def transform_points(points_xyz_um, output_dir, ants_bin=None, chunk_size=1000000):
    """Map pre-oriented sample XYZ points to atlas XYZ (micrometres)."""
    points = np.asarray(points_xyz_um, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite N x 3 XYZ coordinates")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    output_dir = Path(output_dir).resolve()
    affine = output_dir / "F2M_0GenericAffine.mat"
    inverse = output_dir / "F2M_1InverseWarp.nii.gz"
    for path in (affine, inverse):
        if not path.is_file():
            raise FileNotFoundError(path)
    exe = str(Path(ants_bin) / "antsApplyTransformsToPoints") if ants_bin else "antsApplyTransformsToPoints"
    import tempfile
    result = np.empty_like(points)
    with tempfile.TemporaryDirectory(dir=output_dir) as tmp:
        src, dst = Path(tmp)/"moving.csv", Path(tmp)/"moved.csv"
        for start in range(0, len(points), chunk_size):
            block = points[start:start+chunk_size]
            frame = pd.DataFrame(block, columns=["x", "y", "z"])
            frame["t"] = 0
            frame.to_csv(src, index=False)
            subprocess.run([exe, "-d", "3", "-i", str(src), "-o", str(dst),
                            "-t", f"[{affine},1]", "-t", str(inverse)], check=True)
            moved = pd.read_csv(dst)[["x", "y", "z"]].to_numpy()
            if moved.shape != block.shape or not np.isfinite(moved).all():
                raise RuntimeError("Invalid transformed point output")
            result[start:start+len(block)] = moved
    return result
