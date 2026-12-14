"""Manual candidate classification for the lung example (32-byte records)."""
from pathlib import Path
import numpy as np
import joblib
import json

DT_LOCAL = np.dtype([(n, '<f4') for n in ('local_x','local_y','local_z','structureness','signal_average_raw','intensity')] + [('size','<u2'),('padding','<u2'),('signal_background_raw','<f4')])
DT_CLASSIFIED = np.dtype([('is_positive', '?')])

def read_candidates(path):
    path = Path(path)
    if path.stat().st_size % DT_LOCAL.itemsize:
        raise ValueError(f'Invalid candidate record length: {path}')
    return np.fromfile(path, dtype=DT_LOCAL)

def features(data):
    raw = np.column_stack([data['intensity'], data['structureness'], data['signal_average_raw']])
    with np.errstate(divide='ignore', invalid='ignore'):
        # Original notebook uses float64 bias before log and nan_to_num.
        return np.nan_to_num(np.log10(raw.astype(np.float64)))

def classify(data, params):
    if not params['use_manual_boundary']:
        raise NotImplementedError('Only the original lung manual classifier is supported.')
    x = features(data)
    b = params['manual_boundary']
    with np.errstate(over='ignore', invalid='ignore'):
        linear = int(b['a'])*x[:,0] + int(b['b'])*x[:,1] + int(b['c']) > 0
    contrast = data['signal_average_raw'] - data['signal_background_raw'] > params['background_sub']
    return linear & contrast

def classify_view(candidate_dir, output_dir, params):
    files = sorted(Path(candidate_dir).glob('*.bin'))
    if not files:
        raise FileNotFoundError(f'No candidate files in {candidate_dir}')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts, samples = [], []
    for path in files:
        data = read_candidates(path)
        result = np.zeros(len(data), dtype=DT_CLASSIFIED)
        result['is_positive'] = classify(data, params)
        joblib.dump(result, output_dir / (path.stem + '.pkl'), compress=3)
        counts.append((path.stem, len(data), int(result['is_positive'].sum())))
        stride = int(params['num_skip_samples'])
        samples.append((features(data[::stride]), result['is_positive'][::stride]))
    return counts, samples
