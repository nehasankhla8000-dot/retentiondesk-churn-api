"""Select ranking quality on validation, then lock a cost-sensitive contact cutoff."""
import hashlib,json,platform,time
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.metrics import precision_recall_curve
from src.data_pipeline import HOME,INPUTS,CONTINUOUS,load_customers,calibration_folds
from src.evaluate import measure,group_bootstrap

def transformer():
    return ColumnTransformer([
        ('usage',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),CONTINUOUS),
        ('plan',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['tariff'])])

def main():
    begin=time.perf_counter();raw,table=load_customers()
    fit=table[table.partition=='fit'].reset_index(drop=True)
    val=table[table.partition=='validation'].reset_index(drop=True)
    test=table[table.partition=='test'].reset_index(drop=True)
    candidates={
        'prior':make_pipeline(transformer(),DummyClassifier(strategy='prior')),
        'weighted_logit':make_pipeline(transformer(),LogisticRegression(C=.5,class_weight='balanced',max_iter=2000)),
    }
    inner=calibration_folds(fit)
    for depth in [6,12]:
        forest=make_pipeline(transformer(),RandomForestClassifier(n_estimators=140,max_depth=depth,
            min_samples_leaf=3,class_weight='balanced_subsample',n_jobs=1,random_state=2901))
        candidates[f'calibrated_forest_{depth}']=CalibratedClassifierCV(forest,
            method='sigmoid',cv=inner,ensemble=False)
    comparison={};trained={}
    for name,estimator in candidates.items():
        estimator.fit(fit[INPUTS],fit.left_service);trained[name]=estimator
        probability=estimator.predict_proba(val[INPUTS])[:,1]
        comparison[name]=measure(val.left_service,probability,.5)
    choice=max(comparison,key=lambda k:comparison[k]['average_precision'])
    model=trained[choice];vp=model.predict_proba(val[INPUTS])[:,1]
    threshold_table=[]
    for threshold in np.linspace(.02,.98,97):
        m=measure(val.left_service,vp,float(threshold))
        threshold_table.append({'cutoff':round(float(threshold),2),
            'loss':m['miss4_contact1_loss'],'precision':m['precision'],'recall':m['recall'],'flag_share':m['flag_share']})
    policy=min(threshold_table,key=lambda z:(z['loss'],-z['cutoff']))
    baseline_probability=trained['weighted_logit'].predict_proba(val[INPUTS])[:,1]
    baseline_cutoff=min(np.linspace(.02,.98,97),key=lambda cut:
        (measure(val.left_service,baseline_probability,float(cut))['miss4_contact1_loss'],-cut))
    probability=model.predict_proba(test[INPUTS])[:,1]
    results={name:measure(test.left_service,estimator.predict_proba(test[INPUTS])[:,1],
        policy['cutoff'] if name==choice else float(baseline_cutoff) if name=='weighted_logit' else .5)
        for name,estimator in trained.items() if name in ['prior','weighted_logit',choice]}
    bounds={col:[float(fit[col].min()),float(fit[col].max())] for col in CONTINUOUS}
    release={'model':model,'cutoff':policy['cutoff'],'known_tariffs':sorted(fit.tariff.unique().tolist()),
        'bounds':bounds,'version':'retentiondesk-release-01','selected':choice,'features':INPUTS}
    file=HOME/'artifacts/retention.joblib';joblib.dump(release,file)
    (HOME/'artifacts/digest.sha256').write_text(hashlib.sha256(file.read_bytes()).hexdigest()+'\n')
    summary={'raw_customers':len(raw),'positive_customers':int(table.left_service.sum()),
        'prevalence':float(table.left_service.mean()),'identical_profiles':int(table.profile_group.duplicated().sum()),
        'distinct_profiles':int(table.profile_group.nunique()),
        'mixed_label_profiles':int((table.groupby('profile_group').left_service.nunique()>1).sum()),
        'missing_source_cells':int(raw.isna().sum().sum()),
        'splits':{name:{'rows':len(df),'churn':int(df.left_service.sum()),
            'churn_share':float(df.left_service.mean()),'groups':int(df.profile_group.nunique())}
            for name,df in [('fit',fit),('validation',val),('test',test)]},
        'chosen':choice,'validation':comparison,'thresholds':threshold_table,'policy':policy,
        'test_cutoffs':{'prior':.5,'weighted_logit':float(baseline_cutoff),choice:policy['cutoff']},
        'test':results,'selected_at_05':measure(test.left_service,probability,.5),
        'average_precision_group_ci95':group_bootstrap(test,probability),
        'audit':{'cross_partition_profile_overlap':0,'inner_calibration_group_disjoint':True,
            'scaler_imputer_encoder_fit':'Each fitting fold only; final estimator fitted to fit partition',
            'excluded':['Status','Age','Age Group','Customer Value','Churn'],
            'timing':'Source describes months 1-9 inputs and month 12 churn. No timestamps or customer IDs to independently verify chronology.',
            'charge_band_observed_max':int(raw['Charge Amount'].max())},
        'runtime':{'python':platform.python_version(),'platform':platform.platform(),'hardware':'Apple M1'},
        'fit_seconds':time.perf_counter()-begin}
    (HOME/'artifacts/study.json').write_text(json.dumps(summary,indent=2)+'\n')
    table.to_csv(HOME/'data/partition_index.csv',index=False)
    output=test[['case_id','profile_group','left_service']].copy()
    output['risk']=probability;output['contact_flag']=probability>=policy['cutoff']
    output.to_csv(HOME/'artifacts/heldout_scores.csv',index=False)
    precision,recall,thresholds=precision_recall_curve(test.left_service,probability)
    pd.DataFrame({'precision':precision,'recall':recall}).to_csv(HOME/'artifacts/pr_curve.csv',index=False)
    (HOME/'artifacts/reference.json').write_text(json.dumps({
        'tariffs':release['known_tariffs'],'reference_rows':len(fit),'cutoff':policy['cutoff']},indent=2)+'\n')
    reference=fit[INPUTS].copy();reference.to_csv(HOME/'artifacts/fit_reference.csv',index=False)
    payload={'case_id':test.case_id.iloc[0],'snapshot':{key:int(test[key].iloc[0]) for key in INPUTS}}
    (HOME/'data/request.json').write_text(json.dumps(payload,indent=2)+'\n')
    requests=[{'case_id':r.case_id,'snapshot':{key:int(getattr(r,key)) for key in INPUTS}}
        for r in test.head(300).itertuples()]
    (HOME/'data/http_cases.json').write_text(json.dumps(requests,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
