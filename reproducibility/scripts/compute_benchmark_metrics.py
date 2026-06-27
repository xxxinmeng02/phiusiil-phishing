import json, time, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (matthews_corrcoef, recall_score, precision_score, f1_score,
                             average_precision_score, balanced_accuracy_score,
                             accuracy_score, confusion_matrix)
from scipy.stats import friedmanchisquare

run = Path(r'C:/Users/Administrator/Documents/Codex/2026-06-21/ei-an-empirical-comparison-of-machine/work/from_zero_run_v6_20260625/scripts')
severe = pd.read_pickle(run/'severe.pkl')
cleaned = pd.read_pickle(run/'cleaned.pkl')
prefix_train = pd.read_pickle(run/'prefix_train.pkl')
prefix_test = pd.read_pickle(run/'prefix_test.pkl')
groups = json.load(open(run/'feature_groups.json'))
LABEL='label'; DOMAIN='Domain'
y_sev = (severe[LABEL]==0).astype(int).values

def fit_predict(train_df, test_df, cols):
    ytr=(train_df[LABEL]==0).astype(int).values
    yte=(test_df[LABEL]==0).astype(int).values
    sc=StandardScaler()
    Xtr=sc.fit_transform(train_df[cols].fillna(0).values)
    Xte=sc.transform(test_df[cols].fillna(0).values)
    clf=LogisticRegression(max_iter=1000, class_weight='balanced', C=1.0)
    t0=time.perf_counter(); clf.fit(Xtr,ytr); train_s=time.perf_counter()-t0
    pred=clf.predict(Xte)
    score=clf.predict_proba(Xte)[:,1]
    tn, fp, fn, tp = confusion_matrix(yte,pred, labels=[0,1]).ravel()
    return {
        'accuracy': accuracy_score(yte,pred),
        'precision': precision_score(yte,pred, zero_division=0),
        'recall': recall_score(yte,pred, zero_division=0),
        'f1': f1_score(yte,pred, zero_division=0),
        'mcc': matthews_corrcoef(yte,pred),
        'pr_auc': average_precision_score(yte,score),
        'bal_acc': balanced_accuracy_score(yte,pred),
        'train_s': train_s,
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)
    }

def eval_indices(tr, te, cols):
    return fit_predict(severe.iloc[tr], severe.iloc[te], cols)

def aggregate(rows):
    keys=['mcc','recall','pr_auc','bal_acc','train_s','accuracy','precision','f1']
    return {k:{'mean':float(np.mean([r[k] for r in rows])), 'std':float(np.std([r[k] for r in rows], ddof=1)) if len(rows)>1 else 0.0} for k in keys}

def random_cv(cols, seeds=[2026,2027,2028]):
    rows=[]
    for s in seeds:
        skf=StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
        for tr,te in skf.split(np.zeros(len(y_sev)), y_sev):
            rows.append(eval_indices(tr,te,cols))
    return rows

def domain_cv(cols, seeds=[2026,2027,2028]):
    rows=[]; domains=severe[DOMAIN].values; counts=severe.groupby(DOMAIN).size()
    for s in seeds:
        rng=np.random.RandomState(s)
        uniq=np.array(sorted(set(domains))); rng.shuffle(uniq)
        fold_of={}; fold_sizes=[0]*5
        for d in uniq:
            f=int(np.argmin(fold_sizes)); fold_of[d]=f; fold_sizes[f]+=counts[d]
        fold_idx=np.array([fold_of[d] for d in domains])
        for f in range(5):
            te=np.where(fold_idx==f)[0]; tr=np.where(fold_idx!=f)[0]
            rows.append(eval_indices(tr,te,cols))
    return rows

def random_cv_seed(cols, seed=2026):
    rows=[]; skf=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr,te in skf.split(np.zeros(len(y_sev)), y_sev): rows.append(eval_indices(tr,te,cols))
    return rows

def domain_cv_seed(cols, seed=2026):
    return domain_cv(cols,[seed])

out={}
out['table4']={}
for protocol,fn in [('Random 5-fold',random_cv),('Domain-group 5-fold',domain_cv)]:
    for feat in ['full','url_basic']:
        rows=fn(groups[feat])
        out['table4'][protocol+'|'+feat]=aggregate(rows)

out['table5']={}
fold_mcc={}
for protocol,fn in [('Random',random_cv_seed),('Domain-group',domain_cv_seed)]:
    for feat in ['full','source_only','url_basic','url_engineered']:
        rows=fn(groups[feat])
        out['table5'][protocol+'|'+feat]=aggregate(rows)
        if protocol=='Random': fold_mcc[feat]=[r['mcc'] for r in rows]

out['prefix']={}
for feat in ['full','source_only','url_basic','url_engineered']:
    out['prefix'][feat]=fit_predict(prefix_train,prefix_test,groups[feat])

# Friedman on random seed-2026 folds, matching step4 real run.
regs=['url_basic','url_engineered','source_only','full']
stat,p=friedmanchisquare(*[fold_mcc[r] for r in regs])
out['friedman']={'Q':float(stat),'p':float(p), 'fold_mcc':fold_mcc}
means={r:float(np.mean(fold_mcc[r])) for r in regs}
out['friedman']['mean_mcc']=means
out['friedman']['effects_vs_url_engineered']={
    'URL-engineered vs URL-basic': means['url_engineered']-means['url_basic'],
    'URL-engineered vs Source-only': means['url_engineered']-means['source_only'],
    'URL-engineered vs Full': means['url_engineered']-means['full'],
}

# Existing controls from real run
out['controls']={
 'url_basic': {'prefix_mcc':0.9902,'random_mean':0.9945,'random_std':0.0008,'delta':-0.0043,'ci':'[-0.0044, -0.0041]','tail':0.0099},
 'url_engineered': {'prefix_mcc':0.9965,'random_mean':0.9997,'random_std':0.0002,'delta':-0.0032,'ci':'[-0.0032, -0.0032]','tail':0.0099},
}

Path(run/'benchmark_metrics.json').write_text(json.dumps(out,indent=2),encoding='utf-8')

def ms(x): return f"{x['mean']:.4f} ± {x['std']:.4f}"
print(json.dumps(out['prefix'], indent=2))
print('TABLE4')
for k,v in out['table4'].items(): print(k, ms(v['mcc']), ms(v['recall']), ms(v['pr_auc']), ms(v['bal_acc']))
print('TABLE5')
for k,v in out['table5'].items(): print(k, ms(v['mcc']), ms(v['recall']), ms(v['pr_auc']), f"{v['train_s']['mean']:.3f} ± {v['train_s']['std']:.3f}")
print('FRIEDMAN', stat,p, means)
