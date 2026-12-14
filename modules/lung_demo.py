"""Density preparation for the lung registration example (XYZ micrometres)."""
import numpy as np
import tifffile
from pathlib import Path

def load_points(path):
    a = np.load(path, allow_pickle=False)
    if a.ndim != 2 or 3 not in a.shape:
        raise ValueError("Expected 3 x N or N x 3 points")
    a = a.T if a.shape[0] == 3 else a
    if len(a) == 0 or not np.isfinite(a).all():
        raise ValueError("Empty or nonfinite coordinates")
    return a

def density(points, shape_zyx, voxel_um=50, chunk_size=1000000):
    """Nearest voxel centre binning, origin (0,0,0), image array ZYX."""
    shape = np.asarray(shape_zyx, dtype=int)
    if shape.shape != (3,) or np.any(shape <= 0) or voxel_um <= 0:
        raise ValueError("Invalid grid")
    counts = np.zeros(tuple(shape), dtype=np.uint32)
    for start in range(0, len(points), chunk_size):
        idx = np.floor(points[start:start+chunk_size, ::-1]/voxel_um+0.5).astype(np.int64)
        if np.any(idx < 0) or np.any(idx >= shape):
            raise ValueError("Points outside grid; check origin and shape")
        np.add.at(counts, tuple(idx.T), 1)
    return counts

def select_lobe(points, labels, label, voxel_um=50):
    """Select a lobe using a label image in the same coordinate frame."""
    idx = np.floor(points[:, ::-1]/voxel_um+0.5).astype(np.int64)
    valid = ((idx >= 0) & (idx < np.array(labels.shape))).all(axis=1)
    if not valid.all():
        raise ValueError("Points outside label image")
    return points[labels[tuple(idx.T)] == label]
