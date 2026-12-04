import copy,json
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from serving.app import app,decide,read_release
from serving.schemas import RiskRequest
from src.data_pipeline import HOME,INPUTS,load_customers,calibration_folds

@pytest.fixture
def payload():return json.loads((HOME/'data/request.json').read_text())

def test_outer_and_calibration_groups_do_not_cross():
    _,d=load_customers()
    for group,g in d.groupby('profile_group'):assert g.partition.nunique()==1
    fit=d[d.partition=='fit'].reset_index(drop=True)
    for train,held in calibration_folds(fit):
        assert set(fit.profile_group.iloc[train]).isdisjoint(set(fit.profile_group.iloc[held]))

def test_endpoint_names_contract_and_case_id(payload):
    with TestClient(app) as client:
        assert client.get('/health').status_code==200
        response=client.post('/predict',json=payload)
        assert response.status_code==200 and response.json()['case_id']==payload['case_id']
        assert 0<=response.json()['churn_probability']<=1

@pytest.mark.parametrize('fault',['missing','null','negative','text','target','extra','flag'])
def test_invalid_payload_returns_422(payload,fault):
    s=payload['snapshot']
    if fault=='missing':del s['talk_seconds']
    if fault=='null':s['talk_seconds']=None
    if fault=='negative':s['call_count']=-1
    if fault=='text':s['call_count']='50'
    if fault=='target':s['left_service']=1
    if fault=='extra':payload['account_status']=2
    if fault=='flag':s['complaint']=True
    with TestClient(app) as client:assert client.post('/predict',json=payload).status_code==422

def test_unseen_tariff_and_extreme_usage_need_review(payload):
    with TestClient(app) as client:
        payload['snapshot']['tariff']=99
        response=client.post('/predict',json=payload).json()
        assert response['disposition']=='MANUAL_REVIEW' and 'unknown_tariff' in response['warnings']
        payload['snapshot']['tariff']=1;payload['snapshot']['talk_seconds']=100_000_000
        response=client.post('/predict',json=payload).json()
        assert response['disposition']=='MANUAL_REVIEW'

def test_artifact_missing_fails_closed(monkeypatch,tmp_path,payload):
    monkeypatch.setenv('RETENTION_ARTIFACTS',str(tmp_path))
    with TestClient(app) as client:
        assert client.get('/health').status_code==503
        assert client.post('/predict',json=payload).status_code==503

def test_corrupt_artifact_never_loads(monkeypatch,tmp_path,payload):
    (tmp_path/'retention.joblib').write_bytes(b'corrupt')
    (tmp_path/'digest.sha256').write_text('0'*64)
    monkeypatch.setenv('RETENTION_ARTIFACTS',str(tmp_path))
    with TestClient(app) as client:assert client.get('/health').status_code==503

def test_scoring_exception_returns_503(payload):
    class Faulty:
        def predict_proba(self,x):raise RuntimeError('model failure')
    with TestClient(app) as client:
        app.state.release['model']=Faulty()
        assert client.post('/predict',json=payload).status_code==503

def test_probability_matches_frozen_evaluation():
    d=pd.read_csv(HOME/'data/partition_index.csv');held=d[d.partition=='test'].reset_index(drop=True)
    release=read_release(HOME/'artifacts');expected=pd.read_csv(HOME/'artifacts/heldout_scores.csv')
    probability=release['model'].predict_proba(held[INPUTS])[:,1]
    np.testing.assert_allclose(probability,expected.risk.to_numpy(),atol=1e-12)
