import sys, time, numpy as np, pandas as pd
sys.path.insert(0,'src')
import p4_sim as s
from sklearn.preprocessing import OneHotEncoder
P='/mnt/user-data/uploads/MDM/aoi-false-call-classification/data/dataset.csv.gz'
df=pd.read_csv(P,index_col=0)
y=df['class'].to_numpy(); n=len(df); dev=n//2
num=df.drop(columns=s.CATEGORICAL+['class','timestamp'])
enc=OneHotEncoder(sparse_output=False,dtype=np.float32).fit(df[s.CATEGORICAL])
# boards: rows sharing a timestamp
ts=df['timestamp'].to_numpy()
cnt=pd.Series(ts[dev:]).value_counts()
days=pd.to_datetime(df['timestamp']).dt.normalize()[dev:].nunique()
print('test rows',n-dev,'boards',len(cnt),'calls/board mean',round(cnt.mean(),1),'median',cnt.median(),'p99',cnt.quantile(.99),'max',cnt.max())
Xd=np.hstack([num.to_numpy(np.float32)[:dev],enc.transform(df[s.CATEGORICAL].iloc[:dev])]); yd=y[:dev]
m=s.make_forest(0,{"n_estimators":300,"min_samples_leaf":5}); m.set_params(n_jobs=4)
t0=time.time(); m.fit(Xd,yd); print('train s',round(time.time()-t0,1),'rows',dev)
m.set_params(n_jobs=1)
groups=[g.index for _,g in df.iloc[dev:].groupby('timestamp')]
rng=np.random.default_rng(0); pick=rng.choice(len(groups),400,replace=False)
tot=[];feat=[];sc=[]
for i in pick:
    sub=df.iloc[groups[i]]
    t=time.perf_counter()
    X=np.hstack([sub.drop(columns=s.CATEGORICAL+['class','timestamp']).to_numpy(np.float32),enc.transform(sub[s.CATEGORICAL])])
    t1=time.perf_counter()
    m.predict_proba(X)
    t2=time.perf_counter()
    feat.append(t1-t);sc.append(t2-t1);tot.append(t2-t)
f=lambda a:(round(1000*np.median(a),1),round(1000*np.percentile(a,99),1),round(1000*np.max(a),1))
print('ms per board (median,p99,max): features',f(feat),'scoring',f(sc),'total',f(tot))
big=max(groups,key=len); sub=df.iloc[big]
X=np.hstack([sub.drop(columns=s.CATEGORICAL+['class','timestamp']).to_numpy(np.float32),enc.transform(sub[s.CATEGORICAL])])
t=time.perf_counter(); m.predict_proba(X); print('largest board',len(big),'calls',round(1000*(time.perf_counter()-t),1),'ms')
