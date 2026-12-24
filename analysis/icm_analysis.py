import pandas as pd, numpy as np, json, glob, sys
from scipy import stats
import os
R=os.environ.get("DAM_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
def ci(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    return stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)) if len(x)>1 else np.nan
def per_seed_maxrisk(ds):
    a=pd.read_csv(f"{R}/{ds}/attacks_by_attribute.csv",dtype={"param":str})
    rob=a.groupby(["method","param","seed","attr","scenario"]).lift.max().unstack("scenario")
    rob["risk"]=rob[["direct","corr"]].max(1)
    return rob.reset_index()
def summary(ds, taus=(0.25,0.4)):
    res=pd.read_csv(f"{R}/{ds}/results_by_seed.csv",dtype={"param":str})
    rob=per_seed_maxrisk(ds)
    g=rob.groupby(["method","param","seed"])
    ms=g.risk.max().rename("max_risk").reset_index()
    out=[]
    for tau in taus:
        sat=rob.assign(ok=rob.risk<=tau).groupby(["method","param","seed"]).ok.mean().rename(f"sat{tau}").reset_index()
        ms=ms.merge(sat,on=["method","param","seed"])
    m=res.merge(ms,on=["method","param","seed"])
    cols=["AUC","L_direct","L_corr","max_risk","link_top1","EO","IL"]+[f"sat{t}" for t in taus]
    agg=m.groupby(["method","param"],sort=False)[cols].agg(["mean",ci]).round(3)
    return m,agg,rob
if __name__=="__main__":
    ds=sys.argv[1]
    m,agg,rob=summary(ds)
    pd.set_option("display.width",260); pd.set_option("display.max_columns",40)
    sel=agg.loc[[i for i in agg.index if i[0] in ("Raw","Uniform","Local-DP","NSGA-III-3obj","RandomSearch-3obj","DAM","DAM-S","DSS-only")]]
    print(sel.xs("mean",axis=1,level=1))
    print(sel.xs("ci",axis=1,level=1)[["AUC","max_risk","link_top1","EO"]])
    runs=pd.read_csv(f"{R}/{ds}/dam_runs.csv"); print(runs.groupby(["variant","tau"])[["iters","evals","n_masked","sec"]].mean().round(1))
    for (v,t),d in runs.groupby(["variant","tau"]):
        inf=d.infeasible.fillna("").str.split(";").explode(); inf=inf[inf!=""]
        print(v,t,"infeasible counts:",inf.value_counts().to_dict(), "| masked:", d.masked.str.split(";").explode().value_counts().to_dict())
    # per attribute risk DAM vs DAM-S
    r=rob[rob.method.isin(["DAM","DAM-S","Raw"])].groupby(["method","param","attr"])[["direct","corr","risk"]].mean().round(3)
    print(r.to_string())
    imp=pd.read_csv(f"{R}/{ds}/dam_importances.csv")
    print(imp.groupby(["target","attr"]).share.mean().round(3).groupby(level=0,group_keys=False).nlargest(3).to_string())
    # blocked eo
    for f in sorted(glob.glob(f"{R}/{ds}/dam_seed*_tau*.json")):
        j=json.load(open(f)); print(f.split("/")[-1], "blockedEO",j.get("blocked_eo"), "inf",j["infeasible"])
