import numpy as np, time
from imblearn.ensemble import BalancedRandomForestClassifier
rng=np.random.default_rng(0)
n,nd,p=250000,2500,150
X=rng.normal(size=(n,p)).astype(np.float32); y=np.zeros(n,int); y[:nd]=1
X[:nd,:10]+=0.8  # overlapping classes -> deep trees
t0=time.time()
m=BalancedRandomForestClassifier(n_estimators=300,max_features='sqrt',min_samples_leaf=5,sampling_strategy='all',replacement=True,bootstrap=False,n_jobs=-1,random_state=0).fit(X,y)
print('train s',round(time.time()-t0,1),'depth',np.mean([e.get_depth() for e in m.estimators_]))
for k in (1,12,60):
    for nj in (1,4):
        m.set_params(n_jobs=nj); ts=[]
        for i in range(30):
            xb=X[rng.integers(0,n,k)]; t=time.perf_counter(); m.predict_proba(xb); ts.append(time.perf_counter()-t)
        print('calls',k,'n_jobs',nj,'median ms',round(1000*np.median(ts),1),'max',round(1000*max(ts),1))
