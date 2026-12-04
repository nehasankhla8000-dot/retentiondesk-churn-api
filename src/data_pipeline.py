"""Use cross-sectional stratified groups: a repeated profile stays in one fold."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

HOME=Path(__file__).resolve().parents[1]
FIELD_MAP={'Call Failure':'failed_calls','Complains':'complaint',
    'Subscription Length':'tenure_months','Charge Amount':'charge_band',
    'Seconds of Use':'talk_seconds','Frequency of use':'call_count',
    'Frequency of SMS':'sms_count','Distinct Called Numbers':'distinct_numbers',
    'Tariff Plan':'tariff'}
INPUTS=list(FIELD_MAP.values())
CONTINUOUS=[x for x in INPUTS if x!='tariff']

def load_customers():
    file=HOME/'data/customer_churn.csv'
    source=json.loads((HOME/'data/source.json').read_text())
    if hashlib.sha256(file.read_bytes()).hexdigest()!=source['sha256']:
        raise ValueError('Customer table checksum differs from the recorded source')
    raw=pd.read_csv(file);raw.columns=[' '.join(c.split()) for c in raw.columns]
    frame=raw[list(FIELD_MAP)+['Churn']].rename(columns=FIELD_MAP|{'Churn':'left_service'})
    frame['profile_group']=pd.util.hash_pandas_object(frame[INPUTS],index=False).astype(str)
    frame['case_id']=['case-'+str(i+1).zfill(5) for i in range(len(frame))]
    frame['partition']='fit'
    folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=2901).split(frame[INPUTS],frame.left_service,frame.profile_group))
    frame.loc[folds[0][1],'partition']='test'
    frame.loc[folds[1][1],'partition']='validation'
    for a,b in [('fit','test'),('fit','validation'),('validation','test')]:
        assert set(frame.loc[frame.partition==a,'profile_group']).isdisjoint(frame.loc[frame.partition==b,'profile_group'])
    return raw,frame

def calibration_folds(frame):
    return list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=3221).split(
        frame[INPUTS],frame.left_service,frame.profile_group))

if __name__=='__main__':
    _,table=load_customers();print(table.groupby('partition').left_service.agg(['size','mean']))
