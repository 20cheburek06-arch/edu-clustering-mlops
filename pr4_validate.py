"""Запуск из корня проекта: python pr4_validate.py --model models/model_v1.joblib
Требуется исходная выборка и точное разбиение ПР3 (CSV train/test).
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
from sklearn.cluster import MiniBatchKMeans
from sklearn.base import clone

COLS = 'lit_adult exp_gdp exp_gov enr_preprim enr_prim enr_sec enr_ter compl_prim compl_lowsec out_school ptr_prim ptr_sec teach_trained gpi'.split()
RANGES = {c:(0,100) for c in COLS}
RANGES.update({c:(0,200) for c in COLS if c.startswith('enr_')})
RANGES.update(exp_gdp=(0,20),ptr_prim=(1,150),ptr_sec=(1,150),gpi=(.2,2))
RNG=np.random.default_rng(42)
OUT=Path('reports/pr4')

def check(df, history, last_year):
    d=df.copy(); issues={}; fatal=[]
    def flag(key,n,critical=False):
        issues[key]=int(n)
        if n and critical: fatal.append(key)
    flag('DQ-02',len(set(COLS+['country_code','year'])-set(d)),True)
    if fatal: return d,issues,fatal
    flag('DQ-01',d[['country_code','year']].isna().any(axis=1).sum()+d.duplicated(['country_code','year']).sum(),True)
    d['year']=pd.to_numeric(d.year,errors='coerce')
    flag('DQ-03',(d.year.isna() | (d.year<=last_year)).sum(),True)
    if 'is_aggregate' not in d: raise ValueError('Нужен is_aggregate из справочника стран')
    agg=d.is_aggregate.astype(str).str.lower().isin(['true','1','1.0','yes'])
    flag('DQ-04',agg.sum()); d=d.loc[~agg].copy()
    n=0
    for c,(lo,hi) in RANGES.items():
        x=pd.to_numeric(d[c],errors='coerce'); bad=(x.notna() & ~x.between(lo,hi)) | (d[c].notna() & x.isna())
        n+=bad.sum(); d[c]=x.mask(bad)
    flag('DQ-05',n)
    fill=d[COLS].notna().mean().mean() if len(d) else 0
    flag('DQ-06',fill<.15,True); issues['fill']=float(fill)
    both=pd.concat([history,d]).sort_values(['country_code','year']).drop_duplicates(['country_code','year'],keep='last')
    pct=[c for c in COLS if c not in ['ptr_prim','ptr_sec','gpi']]
    jumps=both.groupby('country_code')[pct].diff().abs().gt(30)
    annual=both.groupby('country_code').year.diff().eq(1)
    flag('DQ-07',jumps.loc[annual & both.year.gt(last_year)].sum().sum())
    flag('DQ-08',(~d.country_code.isin(history.country_code)).sum())
    return d,issues,fatal

def profiles(panel, year):
    p=panel.loc[panel.year.between(year-4,year)].copy()
    if 'is_aggregate' in p: p=p[~p.is_aggregate.astype(str).str.lower().isin(['true','1','1.0','yes'])]
    p=p.sort_values('year').groupby('country_code',as_index=False).last()
    p=p[p[COLS].notna().mean(axis=1)>=.6].copy(); p['country_id']=p.country_code
    return p.reset_index(drop=True)

def score(z,y):
    if not 1<len(np.unique(y))<len(y): return dict(silhouette=np.nan,db=np.nan,ch=np.nan)
    return dict(silhouette=float(silhouette_score(z,y)),db=float(davies_bouldin_score(z,y)),ch=float(calinski_harabasz_score(z,y)))

def predict(model,x):
    x=x.reset_index(drop=True); z=model[:-1].transform(x); y=model.predict(x)
    if len(y)!=len(x): raise ValueError('Пайплайн изменил число строк')
    return z,y

def psi(a,b):
    a=pd.Series(a).dropna(); b=pd.Series(b).dropna()
    if not len(a) or not len(b): return np.nan
    edges=np.unique(np.quantile(a,np.linspace(0,1,11)))[1:-1]; edges=np.r_[-np.inf,edges,np.inf]
    p=np.histogram(a,edges)[0]+.5; q=np.histogram(b,edges)[0]+.5; p=p/p.sum(); q=q/q.sum()
    return float(np.sum((q-p)*np.log(q/p)))

def save(df,name): df.to_csv(OUT/(name+'.csv'),index=False)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',default='models/model_v1.joblib'); ap.add_argument('--train',default='data/processed/train.csv'); ap.add_argument('--test',default='data/processed/test.csv'); a=ap.parse_args(); OUT.mkdir(parents=True,exist_ok=True)
    m=joblib.load(a.model); train=pd.read_csv(a.train); test=pd.read_csv(a.test)
    for x in [train,test]:
        if 'country_id' not in x: x['country_id']=x.country_code
    assert not set(train.country_id)&set(test.country_id), 'Пересечение train/test'
    z,y=predict(m,test); ztr,ytr=predict(m,train)
    baseline=RNG.integers(0,4,len(test)); alt=clone(m); alt.set_params(model=MiniBatchKMeans(n_clusters=4,batch_size=64,random_state=42,n_init=10)); alt.fit(train); _,ya=predict(alt,test)
    metrics=[]
    for name,labels in [('KMeans',y),('random',baseline),('MiniBatchKMeans',ya)]: metrics.append(dict(model=name,**score(z,labels)))
    save(pd.DataFrame(metrics),'test_metrics')
    boot=[]
    for _ in range(1000):
        ix=RNG.integers(0,len(y),len(y)); s=score(z[ix],y[ix])['silhouette']; t=score(z[ix],ya[ix])['silhouette']; r=score(z[ix],baseline[ix])['silhouette']; boot.append([s,t,r,s-t])
    b=pd.DataFrame(boot,columns=['KMeans','MiniBatchKMeans','random','difference']); save(b,'bootstrap'); save(b.quantile([.025,.975]).reset_index(),'confidence_intervals')
    s=silhouette_samples(z,y); distances=m.steps[-1][1].transform(z); ds=np.sort(distances,axis=1); margin=(ds[:,1]-ds[:,0])/np.maximum(ds[:,1],1e-12)
    diag=test.assign(cluster=y,silhouette=s,margin=margin); save(diag,'diagnostics'); save(diag.iloc[[int(np.argmax(s)),int(np.argmin(s))]],'local_examples')
    fig,ax=plt.subplots(); ax.scatter(z[:,0],z[:,1],c=y,cmap='tab10'); ax.set(xlabel='PC1',ylabel='PC2'); fig.savefig(OUT/'pca.png'); plt.close(fig)
    fig,ax=plt.subplots(); ax.hist(s,bins=15); ax.axvline(0,color='red'); ax.set(xlabel='Silhouette',ylabel='Countries'); fig.savefig(OUT/'silhouette.png'); plt.close(fig)
    slices=[]
    for col in ['region','income_group']:
        if col in test:
            for name,g in diag.groupby(col):
                ix=g.index; slices.append(dict(slice=col,group=name,n=len(g),mean_silhouette=g.silhouette.mean(),**score(z[ix],y[ix])))
    save(pd.DataFrame(slices),'slices')
    imp=[]
    for c in COLS:
        vals=[]
        for _ in range(30):
            x=test.copy(); x[c]=RNG.permutation(x[c].to_numpy()); _,yp=predict(m,x); vals.append(1-adjusted_rand_score(y,yp))
        imp.append(dict(feature=c,importance=np.mean(vals)))
    importance=pd.DataFrame(imp).sort_values('importance',ascending=False); save(importance,'importance')
    fig,ax=plt.subplots(); ax.barh(importance.feature[::-1],importance.importance[::-1]); fig.tight_layout(); fig.savefig(OUT/'importance.png'); plt.close(fig)
    for c in importance.feature.head(3):
        grid=np.unique(train[c].dropna().quantile(np.linspace(.05,.95,15))); rows=[]
        for v in grid:
            x=test.copy(); x[c]=v; _,yp=predict(m,x); rows.append([v,*[(yp==k).mean() for k in range(4)]])
        q=pd.DataFrame(rows,columns=[c,'0','1','2','3']); save(q,'pdp_'+c); q.plot(x=c); plt.ylabel('Cluster assignment share'); plt.tight_layout(); plt.savefig(OUT/('pdp_'+c+'.png')); plt.close()
    robustness=[]
    for kind in ['noise','missing']:
        for level in [.05,.1,.2]:
            for repeat in range(30):
                x=test.copy()
                for c in COLS:
                    if kind=='noise': x[c]=(x[c]+RNG.normal(0,level*train[c].std(),len(x))).clip(*RANGES[c])
                    else: x.loc[RNG.random(len(x))<level,c]=np.nan
                zp,yp=predict(m,x); robustness.append(dict(kind=kind,level=level,repeat=repeat,ari=adjusted_rand_score(y,yp),**score(zp,yp)))
    save(pd.DataFrame(robustness),'robustness')
    history=pd.read_csv('data/processed/base.csv'); last=int(history.year.max()); prev=profiles(history,last); _,py=predict(m,prev); prev=prev.assign(cluster=py); results=[]; drift=[]; checks=[]
    for f in sorted(Path('data/incoming').glob('batch_*.csv')):
        raw=pd.read_csv(f); d,issues,fatal=check(raw,history,last); checks.append(dict(batch=f.stem,**issues,fatal=','.join(fatal)))
        if fatal: continue
        history=pd.concat([history,d],ignore_index=True); last=int(d.year.max()); p=profiles(history,last); zp,yp=predict(m,p); p=p.assign(cluster=yp); common=prev[['country_code','cluster']].merge(p[['country_code','cluster']],on='country_code'); change=(common.cluster_x!=common.cluster_y).mean(); results.append(dict(batch=f.stem,year=last,n=len(p),change=change,**score(zp,yp))); drift.append(dict(batch=f.stem,**{c:psi(train[c],p[c]) for c in importance.feature.head(3)})); prev=p
    save(pd.DataFrame(checks),'quality'); save(pd.DataFrame(results),'batches'); save(pd.DataFrame(drift),'psi')
    for rows,name in [(results,'batches'),(drift,'psi')]:
        if rows:
            q=pd.DataFrame(rows).set_index('batch'); cols=['silhouette','change'] if name=='batches' else list(q.columns); q[cols].plot(marker='o'); plt.tight_layout(); plt.savefig(OUT/(name+'.png')); plt.close()
    # Реальный намеренно поврежденный файл: дубликат и недопустимый паритет.
    raw=pd.read_csv('data/incoming/batch_01.csv'); bad=pd.concat([raw,raw.iloc[[0]]],ignore_index=True); bad.loc[0,'gpi']=-1; bad.to_csv(OUT/'corrupted.csv',index=False); _,issues,fatal=check(bad,pd.read_csv('data/processed/base.csv'),2014); (OUT/'corrupted_result.json').write_text(json.dumps(dict(issues=issues,fatal=fatal),ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__': main()
