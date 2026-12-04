"""Screen measurement drift while distinguishing unknown tariff codes."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from src.data_pipeline import HOME,CONTINUOUS

def main():
    p=argparse.ArgumentParser();p.add_argument('--window',type=Path,required=True);a=p.parse_args()
    reference=pd.read_csv(HOME/'artifacts/fit_reference.csv');window=pd.read_csv(a.window)
    if len(window)<200:raise ValueError('Use at least 200 customer snapshots')
    tests=[]
    for col in CONTINUOUS:
        if not np.isfinite(window[col]).all():raise ValueError(f'Invalid {col}')
        distance,pvalue=ks_2samp(reference[col],window[col])
        tests.append({'field':col,'distance':float(distance),'pvalue':float(pvalue)})
    tests.sort(key=lambda t:t['pvalue']);reject=True
    for rank,item in enumerate(tests):
        reject=reject and item['pvalue']<.05/(len(tests)-rank)
        item['holm_reject']=bool(reject);item['investigate']=bool(reject and item['distance']>.15)
    unknown=float((~window.tariff.isin(reference.tariff.unique())).mean())
    print(json.dumps({'rows':len(window),'ks_checks':tests,'unknown_tariff_share':unknown,
        'action':'INVESTIGATE' if unknown>0 or any(t['investigate'] for t in tests) else 'KEEP_OBSERVING'},indent=2))

if __name__=='__main__':main()
