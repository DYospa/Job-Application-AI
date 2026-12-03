"""Validation-only selection; use --archive for exploratory V1 DS1 sample."""
import argparse, json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import precision_recall_curve
from train_baseline import build_pipeline, metrics, best_threshold, load
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data'))
from build_dataset import add_features, dedupe, split, company_key, MIN_WORDS

def threshold_for_recall(y, p, floor=.85):
    precision, recall, thresholds = precision_recall_curve(y,p)
    valid = np.flatnonzero(recall[:-1] >= floor)
    return float(thresholds[valid[np.argmax(precision[valid])]])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=Path('data/processed/v2')); ap.add_argument('--archive',type=Path); ap.add_argument('--out',type=Path,default=Path('reports/fraud_tuning_v1_sample')); args=ap.parse_args()
    if args.archive:
        with zipfile.ZipFile(args.archive) as z: d=pd.read_csv(z.open('balanced_all.csv'),low_memory=False)
        d=d[d.source=='ds1_srisai'].rename(columns={'company':'company_text','salary':'salary_raw'}).copy()
        d=add_features(d); d,_=dedupe(d[d.desc_words>=MIN_WORDS]); d=d.reset_index(drop=True)
        d['company_key']=company_key(d.company_text,d.index)
        sets=list(split(d)); provenance='exploratory V1 DS1 sample; not original V2'
    else:
        sets=[load(args.data/f'{s}.csv') for s in ('train','val','test')]; provenance='provided V2 splits'
    for d in sets:
        d['text']=d.title.fillna('')+' . '+d.description.fillna('')
        if set(d.fraudulent.unique())!={0,1}: raise ValueError('Both labels required in each split')
    tr,va,te=sets
    if all('company_key' in d for d in sets):
        groups=[set(d.company_key) for d in sets]
        if any(groups[i]&groups[j] for i,j in [(0,1),(0,2),(1,2)]): raise ValueError('Company overlap')
    y=va.fraudulent.values; candidates=[]; baseline=None
    for c,ng in [(3,(1,2)),(.3,(1,2)),(1,(1,2)),(10,(1,2)),(3,(1,1)),(3,(1,3))]:
        model=build_pipeline(C=c,ngram=ng); model.fit(tr,tr.fraudulent); p=model.predict_proba(va)[:,1]; t=best_threshold(y,p); m=metrics(y,p,t)
        candidates.append((m['pr_auc'],model,t,{'C':c,'ngram':ng,'validation':m})); print(c,ng,m['pr_auc'],flush=True)
        if baseline is None: baseline=candidates[-1]
    winner=max(candidates,key=lambda x:x[0]); rows=[]
    for name,entry in [('baseline',baseline),('selected',winner)]:
        _,model,t,cfg=entry; pv=model.predict_proba(va)[:,1]; pt=model.predict_proba(te)[:,1]
        for policy,threshold in [('f1',t),('recall85',threshold_for_recall(y,pv))]:
            rows.append({'model':name,'policy':policy,'threshold':threshold,**metrics(te.fraudulent,pt,threshold)})
    args.out.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(args.out/'test_metrics.csv',index=False)
    (args.out/'selection.json').write_text(json.dumps({'provenance':provenance,'splits':[{'rows':len(d),'fraud':int(d.fraudulent.sum())} for d in sets],'candidates':[x[3] for x in candidates],'selected':winner[3]},indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    if not args.archive: joblib.dump({'pipeline':winner[1],'threshold':winner[2]},args.out/'candidate.joblib')
if __name__=='__main__': main()
