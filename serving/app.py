"""A ready release is required before any retention decision can be issued."""
from contextlib import asynccontextmanager
from pathlib import Path
import hashlib,json,logging,os,time
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI,HTTPException
from serving.schemas import RiskRequest,RiskResponse
from src.data_pipeline import HOME,INPUTS

log=logging.getLogger('retentiondesk')

def read_release(folder):
    p=Path(folder);file=p/'retention.joblib'
    if hashlib.sha256(file.read_bytes()).hexdigest()!=(p/'digest.sha256').read_text().strip():
        raise ValueError('Release checksum failed')
    value=joblib.load(file) # Trusted release files only.
    if value['features']!=INPUTS:raise ValueError('Incompatible feature contract')
    return value

def decide(request,release):
    values=request.snapshot.model_dump();warnings=[]
    if values['tariff'] not in release['known_tariffs']:warnings.append('unknown_tariff')
    for field,(low,high) in release['bounds'].items():
        margin=max(1.,high-low)*.25
        if values[field]<max(0,low-margin) or values[field]>high+margin:
            warnings.append('outside_reference_range:'+field)
    probability=float(release['model'].predict_proba(pd.DataFrame([values])[INPUTS])[0,1])
    if not np.isfinite(probability) or not 0<=probability<=1:raise ValueError('Invalid probability')
    disposition='MANUAL_REVIEW' if warnings else ('CONTACT_CANDIDATE' if probability>=release['cutoff'] else 'NO_CONTACT_FLAG')
    return {'case_id':request.case_id,'release':release['version'],
        'churn_probability':probability,'threshold':release['cutoff'],
        'disposition':disposition,'warnings':warnings}

@asynccontextmanager
async def life(app):
    app.state.release=None
    try:app.state.release=read_release(os.environ.get('RETENTION_ARTIFACTS',HOME/'artifacts'))
    except Exception:log.exception('Release could not be loaded')
    yield

app=FastAPI(title='RetentionDesk - contact planning',version='1.0',lifespan=life)

@app.middleware('http')
async def elapsed(request,call_next):
    begin=time.perf_counter();response=await call_next(request)
    response.headers['X-Server-Milliseconds']=f'{1000*(time.perf_counter()-begin):.3f}'
    return response

@app.get('/health')
def health():
    if app.state.release is None:raise HTTPException(503,'No approved release available')
    return {'ready':True,'release':app.state.release['version']}

@app.post('/predict',response_model=RiskResponse)
def predict(request:RiskRequest):
    if app.state.release is None:raise HTTPException(503,'Scoring unavailable; defer the contact decision')
    try:return decide(request,app.state.release)
    except Exception:
        log.exception('Inference failed')
        raise HTTPException(503,'Scoring failed; defer the contact decision')
