import numpy as np
import pandas as pd

def evaluate_counts(df):
    """Original CSV layout: region followed by 3 triplets (detected, TP, reference)."""
    if df.shape[1] != 10: raise ValueError('Expected region plus nine count columns')
    counts = df.iloc[:,1:].to_numpy(dtype=float).reshape(-1,3,3)
    d,t,r = counts.transpose(2,0,1)
    if not np.isfinite(counts).all() or (counts<0).any() or (counts!=np.floor(counts)).any() or (t>d).any() or (t>r).any(): raise ValueError('Invalid counts')
    def div(a,b): return np.divide(a,b,out=np.full(a.shape,np.nan),where=b!=0)
    metrics = np.stack([div(t,r),div(t,d),div(2*t,d+r)],axis=-1)
    rows=[]
    for i,region in enumerate(df.iloc[:,0]):
        for j in range(3): rows.append([region,j+1,*metrics[i,j]])
    detail=pd.DataFrame(rows,columns=['region','replicate','TPR','PPV','F1'])
    summary=[]
    for i,region in enumerate(df.iloc[:,0]):
        summary.append([region,*np.mean(metrics[i],axis=0),*np.std(metrics[i],axis=0,ddof=0)])
    return detail,pd.DataFrame(summary,columns=['region','TPR_mean','PPV_mean','F1_mean','TPR_sd','PPV_sd','F1_sd'])
