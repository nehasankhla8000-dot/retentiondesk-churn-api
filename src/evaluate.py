"""Ranking, probability and contact-policy measures for an imbalanced target."""
import numpy as np
from sklearn.metrics import (average_precision_score,roc_auc_score,brier_score_loss,
    f1_score,precision_score,recall_score,confusion_matrix,precision_recall_curve)

def measure(y,probability,cutoff):
    y=np.asarray(y);p=np.asarray(probability);flag=p>=cutoff
    tn,fp,fn,tp=confusion_matrix(y,flag,labels=[0,1]).ravel()
    precision,recall,_=precision_recall_curve(y,p)
    return {'average_precision':float(average_precision_score(y,p)),
        'roc_auc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),
        'macro_f1':float(f1_score(y,flag,average='macro')),
        'precision':float(precision_score(y,flag,zero_division=0)),
        'recall':float(recall_score(y,flag,zero_division=0)),
        'recall_at_precision_065':float(np.max(recall[precision>=.65])) if np.any(precision>=.65) else 0.,
        'confusion':{'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)},
        'miss4_contact1_loss':float((4*fn+fp)/len(y)),
        'flag_share':float(flag.mean())}

def group_bootstrap(frame,p,repetitions=800):
    ids=frame.profile_group.to_numpy();unique=np.unique(ids);y=frame.left_service.to_numpy()
    rows={g:np.flatnonzero(ids==g) for g in unique};rng=np.random.default_rng(733)
    samples=[]
    for _ in range(repetitions):
        ix=np.concatenate([rows[g] for g in rng.choice(unique,len(unique),replace=True)])
        if len(np.unique(y[ix]))==2:samples.append(average_precision_score(y[ix],p[ix]))
    return np.quantile(samples,[.025,.975]).tolist()
