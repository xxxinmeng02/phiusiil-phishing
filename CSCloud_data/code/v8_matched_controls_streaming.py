import json, gc
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import matthews_corrcoef

run = Path(r'C:/Users/Administrator/Documents/Codex/2026-06-21/ei-an-empirical-comparison-of-machine/work/from_zero_run_v6_20260625/scripts')
df = pd.read_pickle(run/'cleaned.pkl')
prefix_train = pd.read_pickle(run/'prefix_train.pkl')
prefix_test = pd.read_pickle(run/'prefix_test.pkl')
groups = json.load(open(run/'feature_groups.json'))
LABEL='label'; DOMAIN='Domain'; SEED=2026; N=100
n_test_p=int((prefix_test[LABEL]==0).sum()); n_test_l=int((prefix_test[LABEL]==1).sum())
n_train_p=int((prefix_train[LABEL]==0).sum()); n_train_l=int((prefix_train[LABEL]==1).sum())
phish=df[df[LABEL]==0]
legit=df[df[LABEL]==1]

def mcc_on(train, test, cols):
    ytr=(train[LABEL]==0).astype(int).values
    yte=(test[LABEL]==0).astype(int).values
    sc=StandardScaler()
    Xtr=sc.fit_transform(train[cols].fillna(0).values)
    Xte=sc.transform(test[cols].fillna(0).values)
    clf=LogisticRegression(max_iter=1000, class_weight='balanced')
    clf.fit(Xtr,ytr)
    pred=clf.predict(Xte)
    return float(matthews_corrcoef(yte, pred))

def domain_summary(x):
    counts=x.groupby(DOMAIN).size().values
    return {
        'records':int(len(x)), 'unique_domains':int(len(counts)),
        'singleton_domains':int((counts==1).sum()),
        'singleton_domain_ratio':float((counts==1).mean()),
        'record_singleton_ratio':float((counts[counts==1].sum()/len(x))),
        'mean_records_per_domain':float(counts.mean()),
        'median_records_per_domain':float(np.median(counts)),
        'p90_records_per_domain':float(np.percentile(counts,90)),
        'max_records_per_domain':int(counts.max())
    }

out={'n_test_p':n_test_p,'n_test_l':n_test_l,'n_train_p':n_train_p,'n_train_l':n_train_l,
     'prefix_test_domain':domain_summary(prefix_test), 'prefix_train_domain':domain_summary(prefix_train), 'controls':{}}
for name in ['url_basic','url_engineered']:
    out['controls'][name]={'rows':[], 'mccs':[]}
    out['controls'][name]['prefix_mcc']=mcc_on(prefix_train,prefix_test,groups[name])

accepted=0; seed_cursor=SEED; attempts=0
while accepted < N:
    s=seed_cursor; seed_cursor+=1; attempts+=1
    test_p=phish.sample(n=n_test_p, random_state=s)
    test_l=legit.sample(n=n_test_l, random_state=s)
    test=pd.concat([test_p,test_l])
    test_dom=set(test[DOMAIN])
    pool=df.drop(test.index)
    pool=pool[~pool[DOMAIN].isin(test_dom)]
    pool_p=pool[pool[LABEL]==0]
    pool_l=pool[pool[LABEL]==1]
    if len(pool_p)<n_train_p or len(pool_l)<n_train_l:
        continue
    train=pd.concat([
        pool_p.sample(n=n_train_p, random_state=s+10000),
        pool_l.sample(n=n_train_l, random_state=s+20000)
    ])
    test_ds=domain_summary(test); train_ds=domain_summary(train)
    base_row={'seed':s}
    for k,v in test_ds.items(): base_row['test_'+k]=v
    for k,v in train_ds.items(): base_row['train_'+k]=v
    for name in ['url_basic','url_engineered']:
        m=mcc_on(train,test,groups[name])
        out['controls'][name]['mccs'].append(m)
        row=dict(base_row); row['mcc']=m
        out['controls'][name]['rows'].append(row)
    accepted+=1
    if accepted % 10 == 0:
        print('accepted', accepted, 'last_seed', s, flush=True)
    del test_p,test_l,test,pool,pool_p,pool_l,train
    gc.collect()

for name in ['url_basic','url_engineered']:
    arr=np.array(out['controls'][name]['mccs'])
    prefix_mcc=out['controls'][name]['prefix_mcc']
    rng=np.random.RandomState(SEED)
    boot=[]
    for _ in range(10000):
        samp=rng.choice(arr,size=len(arr),replace=True)
        boot.append(prefix_mcc-samp.mean())
    lo,hi=np.percentile(boot,[2.5,97.5])
    k=int((arr<=prefix_mcc).sum())
    tab=pd.DataFrame(out['controls'][name]['rows'])
    out['controls'][name].update({
        'mean_mcc':float(arr.mean()), 'sample_sd':float(arr.std(ddof=1)),
        'delta':float(prefix_mcc-arr.mean()), 'bootstrap_ci':[float(lo),float(hi)],
        'tail_k':k, 'tail':float((k+1)/(N+1)),
        'summary_mean':{c:float(tab[c].mean()) for c in tab.columns if c!='seed'},
        'summary_sd':{c:float(tab[c].std(ddof=1)) for c in tab.columns if c!='seed'},
    })
    del out['controls'][name]['mccs']

out['attempts']=attempts; out['last_seed']=seed_cursor-1
(run/'v8_matched_control_streaming.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print('attempts', attempts, 'last_seed', seed_cursor-1)
print('prefix test domain', out['prefix_test_domain'])
for name,v in out['controls'].items():
    print(name, 'prefix', f"{v['prefix_mcc']:.8f}", 'mean', f"{v['mean_mcc']:.8f}", 'sd', f"{v['sample_sd']:.8f}", 'delta', f"{v['delta']:.8f}", 'ci', [f'{x:.8f}' for x in v['bootstrap_ci']], 'tail', v['tail'])
    sm=v['summary_mean']; ss=v['summary_sd']
    print('test unique mean±sd', sm['test_unique_domains'], ss['test_unique_domains'], 'singleton dom ratio', sm['test_singleton_domain_ratio'], 'record singleton', sm['test_record_singleton_ratio'], 'max', sm['test_max_records_per_domain'])
    print('train unique mean±sd', sm['train_unique_domains'], ss['train_unique_domains'], 'singleton dom ratio', sm['train_singleton_domain_ratio'], 'record singleton', sm['train_record_singleton_ratio'], 'max', sm['train_max_records_per_domain'])
