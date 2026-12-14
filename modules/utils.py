import os, glob, json, time, copy, shutil, re
import numpy as np
import pandas as pd
import scipy.ndimage
from scipy.spatial.transform import Rotation
import cv2
import joblib
import tifffile
import matplotlib.pyplot as plt
import nibabel as nib
import ants
import SimpleITK as sitk

def make_dir(path):
    os.makedirs(path, exist_ok=True)
    return

def tif2nii(np_img,nii_path,nii_voxel_unit_xy,nii_voxel_unit_z):
    nii_img = nib.Nifti1Image(np.swapaxes(np_img,0,2), affine=None)
    aff = np.diag([nii_voxel_unit_xy,nii_voxel_unit_xy,nii_voxel_unit_z,1])
    nii_img.header.set_qform(aff, code=2)
    nii_img.to_filename(nii_path)
    return

def tif2nii_no_save(np_img,nii_voxel_unit_x,nii_voxel_unit_y,nii_voxel_unit_z):
    nii_img = nib.Nifti1Image(np.swapaxes(np_img,0,2), affine=None)
    aff = np.diag([nii_voxel_unit_x,nii_voxel_unit_y,nii_voxel_unit_z,1])
    nii_img.header.set_qform(aff, code=2)
    return nii_img

def make_density_image(list_x,list_y,list_z,size_x,size_y,size_z):
    depth,height,width = size_z,size_y,size_x
    density_img,_ = np.histogramdd(
        np.vstack([list_z,list_y,list_x]).T,
        bins=(depth, height, width),
        range=[(0,depth-1),(0,height-1),(0,width-1)]
    )
    return density_img

def normalize_image(img,Min,Max):
    img[img<Min]=Min
    img[img>Max]=Max
    img = img-Min
    img = img*(1000/Max)
    return img


def line_formula_x(point1,point2):
    x1,y1 = point1
    x2,y2 = point2
    if y2 != y1:
        a = (x2-x1)/(y2-y1)
        b = (-y1*x2 + y2*x1)/(y2-y1)
        return a,b
    if y1 == y2:
        #print("error!!_line_formula_x y1=y2")
        return 0


def line_formula_y(point1,point2):
    x1,y1 = point1
    x2,y2 = point2
    if x2 != x1:
        a = (y2-y1)/(x2-x1)
        b = (-x1*y2 + x2*y1)/(x2-x1)
        return a,b
    if x1 == x2:
        #print("error!!_line_formula_y x1=x2")
        return 0
    
dt_local = np.dtype([
    ('local_x', 'f4'), ('local_y', 'f4'), ('local_z', 'f4'),
    ('structureness', 'f4'), ('blobness', 'f4'),('intensity', 'f4'),
    ('size', 'u2'),('padding', 'u2'),('ratio', 'f4'),
])

def count_images_in_directory(directory):
    image_extensions = {'.bin'}
    image_count = 0
    for root, dirs, files in os.walk(directory):
        for file in files:
            if any(file.endswith(ext) for ext in image_extensions):
                image_count += 1
    return image_count


def resize_3d(img: np.ndarray, factor: float) -> np.ndarray:
    """
    Downsample a (Z, Y, X) array by factor.

    Parameters
    ----------
    img : np.ndarray
        Three-dimensional array (Z, Y, X).
    factor : float
        Downsampling factor.
    """
    if img.ndim != 3:
        raise ValueError(f"Expected a 3D image: shape={img.shape}")

    if factor <= 0:
        raise ValueError("factor must be positive")

    depth, height, width = img.shape

    new_depth = max(1, round(depth / factor))
    new_height = max(1, round(height / factor))
    new_width = max(1, round(width / factor))


    resized_xy = np.stack(
        [
            cv2.resize(
                img[z],
                (new_width, new_height),
                interpolation=cv2.INTER_AREA,
            )
            for z in range(depth)
        ],
        axis=0,
    )


    resized_xyz = np.stack(
        [
            cv2.resize(
                resized_xy[:, :, x],
                (new_height, new_depth),
                interpolation=cv2.INTER_AREA,
            )
            for x in range(new_width)
        ],
        axis=2,
    )

    return resized_xyz