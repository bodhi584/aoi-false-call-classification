"""Step 2 of 2: pack the exported replay (seed 0, incl. 10 % audit) into docs/line_sim_model/replay.json."""
import json, base64, os, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; TMP = ROOT / "results" / "line_sim_tmp"
R = ROOT / "data" / "dataset.csv"
m=np.load(TMP / "meta.npz"); meta=json.load(open(TMP / "meta.json"))
y=m["y"]; day=m["cal_day"]; board=m["board"]; sec=m["sec"]
n_all=440274; n_dev=n_all//2
comp=pd.read_csv(R,usecols=["meta_feat1"])["meta_feat1"].to_numpy()[n_dev:]
N=len(y); print("joints",N)
# boards in time order (rows already in time order; board ids contiguous?)
starts=np.flatnonzero(np.r_[True, board[1:]!=board[:-1]])
assert len(starts)==len(np.unique(board)), "board not contiguous"
B=len(starts); print("boards",B)
b64=lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
out={"n":N,"boards":B,"ucl":meta["phase1"]["c-chart"],"cl":meta["phase1"]["centre"],"phase1_boards":meta["phase1"]["boards"],
 "bstart":b64(starts.astype(np.uint32)),"bday":b64(day[starts].astype(np.uint8)),"bsec":b64(sec[starts].astype(np.uint32)),
 "y":b64(y.astype(np.uint8)),"comp":b64(comp.astype(np.uint8)),"seeds":[]}
summ=[]
for entry in meta["seeds"]:
    s=entry["seed"]
    z=np.load(TMP / f"seed{s}.npz"); rel=z["rel"]; aud=z["aud"]; new=z["new"]; sc=z["score"]
    assert not np.isnan(sc).any()
    assert not (aud & ~rel).any(), "audit flag set on non-released call"
    q=np.clip(np.round(255*(np.log10(np.maximum(sc,1e-4))+4)/4),0,255).astype(np.uint8)
    wins=entry["windows"]
    out["seeds"].append({"seed":s,"rel":b64(rel.astype(np.uint8)),"aud":b64(aud.astype(np.uint8)),"score":b64(q),"windows":wins})
    td=y==1
    r={}
    for name,R_ in (("model",rel),("spc",new)):
        d=pd.DataFrame({"day":day,"td":td,"miss":R_&td}).groupby("day").sum()
        dm=(d.miss/d.td.replace(0,np.nan)*100).fillna(0)
        r[name]=dict(missed=100*(R_&td).sum()/td.sum(), released=100*(R_&~td).sum()/(~td).sum(), days_over=sorted(dm[dm>1].index.tolist()))
    r["manual_extra"]=100*(rel&~new).sum()/N
    r["audit_calls"]=int(aud.sum())
    summ.append(r); print(s,r)
out["summary"]=summ
OUT = ROOT / "docs" / "line_sim_model" / "replay.json"
json.dump(out, open(OUT, "w"))
print(os.path.getsize(OUT)/1e6, "MB")
