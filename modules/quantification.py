"""Atlas annotation and cell-count analysis. Coordinates: XYZ in micrometres; images: ZYX."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.ndimage import grey_closing, convolve
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from joblib import Parallel, delayed

XYZ = ["x", "y", "z"]

def label_atlas(points, labels, voxel_um=50, origin=(0,0,0), closing_size=5):
    """Label atlas nuclei using an axis-aligned segmentation in the same coordinate frame."""
    points = np.asarray(points, dtype=float)
    labels = np.asarray(labels)
    if points.ndim != 2 or points.shape[1] != 3 or labels.ndim != 3 or voxel_um <= 0:
        raise ValueError("Expected Nx3 points, ZYX labels and positive spacing")
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite atlas coordinates")
    if closing_size:
        labels = grey_closing(labels, size=(closing_size,)*3, mode="nearest")
    idx = np.floor((points - origin)/voxel_um).astype(np.int64)
    valid = ((idx >= 0) & (idx < np.array(labels.shape[::-1]))).all(axis=1)
    ids = np.zeros(len(points), dtype=np.int64)
    ids[valid] = labels[tuple(idx[valid, ::-1].T)]
    df = pd.DataFrame(points, columns=XYZ)
    df["region_id"] = ids
    df["in_bounds"] = valid
    return df

def annotate(points, atlas, max_distance_um=160, chunk_size=1000000):
    """Transfer nearest atlas nucleus label; unmatched points retain ID 0."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite Nx3 points")
    if len(atlas)==0 or chunk_size <= 0 or max_distance_um <= 0:
        raise ValueError("Empty atlas or invalid settings")
    tree = cKDTree(atlas[XYZ].to_numpy())
    labels = atlas["region_id"].to_numpy(dtype=np.int64)
    ids = np.zeros(len(points), dtype=np.int64)
    distances = np.empty(len(points))
    for start in range(0, len(points), chunk_size):
        d, i = tree.query(points[start:start+chunk_size], k=1, eps=0,
                          distance_upper_bound=max_distance_um)
        valid = np.isfinite(d)
        block = ids[start:start+len(d)]
        block[valid] = labels[i[valid]]
        distances[start:start+len(d)] = d
    result = pd.DataFrame(points, columns=XYZ)
    result["region_id"] = ids
    result["distance_um"] = distances
    result["matched"] = np.isfinite(distances)
    return result

def regional_counts(samples, atlas, volumes_mm3=None):
    """Return per-specimen counts, reference-nucleus ratios and optional densities."""
    reference = atlas.region_id.value_counts()
    regions = sorted(set(reference.index).union(*(set(s.region_id) for s in samples.values())) - {0})
    rows = []
    for name, sample in samples.items():
        counts = sample.region_id.value_counts()
        for region in regions:
            n, ref = int(counts.get(region,0)), int(reference.get(region,0))
            volume = volumes_mm3.get((name,region), np.nan) if volumes_mm3 else np.nan
            rows.append((name,region,n,ref,n/ref if ref else np.nan,
                         n/volume if volume>0 else np.nan))
    return pd.DataFrame(rows, columns=["sample","region_id","count","reference_count",
                                       "ratio_to_reference","density_per_mm3"])

def count_image(points, shape_zyx, voxel_um=50, origin=(0,0,0)):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1]!=3 or not np.isfinite(points).all() or voxel_um<=0:
        raise ValueError("Invalid coordinates or spacing")
    idx = np.floor((points-origin)/voxel_um).astype(np.int64)
    valid = ((idx>=0)&(idx<np.array(shape_zyx[::-1]))).all(axis=1)
    image = np.zeros(shape_zyx,dtype=np.int64)
    np.add.at(image,tuple(idx[valid,::-1].T),1)
    return image

COARSE_ALPHA = np.r_[np.arange(1,10)/1000, np.arange(1,10)/100,
                     np.arange(1,10)/10, 1., 2.]
FINE_ALPHA = np.arange(1,2001)/1000

def nb_test(counts, groups, alphas=COARSE_ALPHA):
    """Wald group p-value from NB GLM selected by likelihood-based BIC."""
    y = np.asarray(counts, dtype=float)
    g = np.asarray(groups)
    if y.ndim!=1 or y.shape!=g.shape or set(g)!={0,1} or not np.isfinite(y).all() or (y<0).any():
        raise ValueError("Expected nonnegative counts and groups coded 0/1")
    if not y.any():
        return 1., 0., np.nan, "all_zero"
    X = sm.add_constant(g)
    best = None
    for alpha in alphas:
        try:
            model = sm.GLM(y,X,family=sm.families.NegativeBinomial(alpha=float(alpha))).fit()
            bic = -2*model.llf + X.shape[1]*np.log(len(y))
            if model.converged and np.isfinite([bic,model.params[1],model.pvalues[1]]).all():
                if best is None or bic < best[0]:
                    best = (bic,float(model.pvalues[1]),float(model.params[1]),float(alpha))
        except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError):
            continue
        except sm.tools.sm_exceptions.PerfectSeparationError:
            continue
    if best is None:
        return 1., np.nan, np.nan, "fit_failed"
    return (*best[1:], "ok")

def regional_test(table, groups, alphas=FINE_ALPHA):
    rows=[]
    for region, block in table.groupby("region_id"):
        if block["sample"].duplicated().any() or set(block["sample"])!=set(groups):
            raise ValueError("Each region must contain one count per specimen")
        rows.append((region,*nb_test(block["count"],block["sample"].map(groups),alphas)))
    result=pd.DataFrame(rows,columns=["region_id","p","log_fold_change","alpha","status"])
    result["q"]=multipletests(result.p,method="fdr_bh")[1]
    return result

def voxelwise_test(images, mask, groups, n_jobs=1, alphas=COARSE_ALPHA, q_threshold=.05):
    """5x5x5 local sum, masked voxelwise NB GLM and BH correction."""
    mask=np.asarray(mask,dtype=bool)
    if not mask.any() or len(images)!=len(groups) or any(np.shape(x)!=mask.shape for x in images):
        raise ValueError("Invalid mask or mismatched sample images")
    kernel=np.ones((5,5,5),dtype=np.int64)
    counts=np.stack([convolve(np.asarray(im,dtype=np.int64),kernel,mode="constant",cval=0)[mask] for im in images])
    fits=Parallel(n_jobs=n_jobs)(delayed(nb_test)(row,groups,alphas) for row in counts.T)
    p=np.array([f[0] for f in fits])
    effect=np.array([f[1] for f in fits])
    q=multipletests(p,method="fdr_bh")[1]
    significant=(q<q_threshold)&np.isfinite(effect)
    signed=np.zeros(len(q))
    signed[significant]=np.sign(effect[significant])*(-np.log10(np.maximum(q[significant],np.finfo(float).tiny)))
    result={}
    for name,values,background in [("p",p,1.),("q",q,1.),("log_fold_change",effect,np.nan),("signed_log10_q",signed,0.),("fit_failed",np.array([f[3]=="fit_failed" for f in fits]),0.)]:
        im=np.full(mask.shape,background,dtype=np.float32)
        im[mask]=values
        result[name]=im
    return result
