"""Extract IBA1-positive cell coordinates from a single-class probability volume."""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi


def detect_cells(raw, probability, voxel_size_xyz=(10, 10, 10), threshold=0.7,
                 min_volume=2, max_volume=64, min_distance=4):
    """Inputs are aligned ZYX arrays; probabilities must be in [0, 1].

    Exclude components of <= min_volume voxels (legacy convention).
    Small components yield rounded geometric centroids; large components
    yield raw-intensity peaks separated by min_distance voxels.
    Output XYZ coordinates are in micrometers relative to array origin.
    """
    raw, probability = np.asarray(raw), np.asarray(probability)
    if raw.ndim != 3 or raw.shape != probability.shape:
        raise ValueError("Raw and probability volumes must have identical ZYX shape")
    if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
        raise ValueError("Export the positive class as probabilities in [0, 1]")
    spacing = np.asarray(voxel_size_xyz, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("Specify three positive XYZ voxel sizes")
    labels, _ = ndi.label((probability > threshold) & (raw > 0))
    rows = []
    for i, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        mask = labels[sl] == i
        volume = int(mask.sum())
        if volume <= min_volume:
            continue
        intensity = raw[sl]
        if volume <= max_volume:
            points = [np.rint(ndi.center_of_mass(mask)).astype(int)]
        else:
            masked = np.where(mask, intensity.astype(float), -np.inf)
            candidates = np.argwhere(mask & (masked == ndi.maximum_filter(masked, size=3)))
            order = np.argsort(-masked[tuple(candidates.T)], kind="stable")
            points = []
            for candidate in candidates[order]:
                if all(np.linalg.norm(candidate - previous) >= min_distance for previous in points):
                    points.append(candidate)
        origin = np.array([a.start for a in sl])
        for point in points:
            xyz = (np.asarray(point) + origin)[::-1] * spacing
            rows.append([*xyz, float(intensity[tuple(point)]), volume])
    return pd.DataFrame(rows, columns=["X", "Y", "Z", "Intensity", "component_volume_voxels"])
