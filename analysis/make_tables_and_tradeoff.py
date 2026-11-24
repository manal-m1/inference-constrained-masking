import pandas as pd, numpy as np, json, glob, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dam_analysis import summary, per_seed_maxrisk, ci, R
OUT=os.environ.get("DAM_FIGURES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")); os.makedirs(OUT, exist_ok=True)
DS=[("adult","Adult"),("bank","Bank Marketing"),("compas","COMPAS")]
TAUS=(0.25,0.4)
def f3(x): return ("%.3f"%x).replace("0.",".",1) if x>=0 else ("$-$%.3f"%-x).replace("0.",".",1)
out={}
# ---------- Table: utility/privacy/fairness/satisfaction
rows=[("DAM","tau=0.25","DAM, $\\tau=0.25$"),("DAM","tau=0.4","DAM, $\\tau=0.40$"),
      ("DAM-S","tau=0.25","DAM-S, $\\tau=0.25$"),("DAM-S","tau=0.4","DAM-S, $\\tau=0.40$"),
      ("NSGA-III-3obj","selected","Optimized (NSGA-III)"),("Uniform","t=1.0","Uniform, $t=1$"),
      ("Local-DP","eps=8","Local DP, $\\varepsilon=8$"),("Local-DP","eps=1","Local DP, $\\varepsilon=1$"),("Raw","-","Raw release")]
lines=[]
stats_out={}
for ds,name in DS:
    m,agg,rob=summary(ds,TAUS)
    stats_out[ds]=(m,agg,rob)
    lines.append("    \\midrule\n    \\multicolumn{7}{l}{\\emph{%s}} \\\\"%name)
    for meth,par,lab in rows:
        a=agg.loc[(meth,par)]
        mu=a.xs("mean",level=1); c=a.xs("ci",level=1)
        tau_col = 0.25 if "0.25" in par else 0.4
        satcol=f"sat{0.25}" ; sat25=mu["sat0.25"]; sat40=mu["sat0.4"]
        lines.append("    %s & %s$\\pm$%s & %s & %s & %s & %s & %s/%s \\\\"%(lab, f3(mu.AUC), f3(c.AUC), f3(mu.max_risk), f3(mu.L_corr), f3(mu.link_top1), f3(mu.EO), f3(sat25), f3(sat40)))
out["table_main"]="\n".join(lines)
# ---------- Table: DAM runs: infeasible, masked, cost
lines=[]
for ds,name in DS:
    runs=pd.read_csv(f"{R}/{ds}/dam_runs.csv")
    for (v,t),d in runs.groupby(["variant","tau"]):
        inf=d.infeasible.fillna("").astype(str).str.split(";").explode(); inf=inf[(inf!="")&(inf!="nan")]
        n_inf=len(inf)
        infs=", ".join(f"{k}~({c})" for k,c in inf.value_counts().items()) or "--"
        lines.append("    %s & %s & %.2f & %.1f & %.0f & %.1f & %.0f & %s \\\\"%(name if (v=="DAM" and t==0.25) else "", v, t, d.iters.mean(), d.evals.mean(), d.n_masked.mean(), d.sec.mean(), infs.replace("_","\\_")))
    lines.append("    \\midrule")
out["table_runs"]="\n".join(lines[:-1])
# ---------- carriers table
lines=[]
for ds,name in DS:
    imp=pd.read_csv(f"{R}/{ds}/dam_importances.csv")
    sh=imp.groupby(["target","attr"]).share.mean()
    tgt={"adult":"class","bank":"y","compas":"two_year_recid"}[ds]
    ytop=sh.loc[tgt].nlargest(3)
    m,agg,rob=stats_out[ds]
    rr=rob[rob.method=="Raw"].groupby("attr")["corr"].mean()
    first=True
    for S in sorted(rr.index):
        top=sh.loc[S].drop(tgt,errors="ignore").nlargest(2)
        ytopset=set(ytop.index)
        txt="; ".join(("\\textbf{%s}"%a.replace("_","\\_") if a in ytopset else a.replace("_","\\_"))+" (%.2f)"%v for a,v in top.items())
        lines.append("    %s & %s & %s & %s \\\\"%(name if first else "", S.replace("_","\\_"), f3(rr[S]), txt)); first=False
    lines.append("    & \\multicolumn{3}{l}{\\emph{Top utility columns for $Y$:} %s} \\\\"%"; ".join(a.replace("_","\\_")+" (%.2f)"%v for a,v in ytop.items()))
    lines.append("    \\midrule")
out["table_carriers"]="\n".join(lines[:-1])
# ---------- per-attribute DAM vs DAM-S on key attrs
key={"adult":["sex","marital-status"],"bank":["housing"],"compas":["sex","race"]}
lines=[]
for ds,name in DS:
    m,agg,rob=stats_out[ds]
    for S in key[ds]:
        vals=[]
        for meth,par in [("Raw","-"),("DAM-S","tau=0.25"),("DAM","tau=0.25"),("Local-DP","eps=8")]:
            d=rob[(rob.method==meth)&(rob.param==par)&(rob.attr==S)]
            vals.append("%s / %s"%(f3(d.direct.mean()),f3(d["corr"].mean())))
        lines.append("    %s & %s & %s \\\\"%(name,S.replace("_","\\_")," & ".join(vals)))
out["table_attr"]="\n".join(lines)
# ---------- paired DAM vs DAM-S and vs Uniform t=1
txt=[]
for ds,name in DS:
    m,agg,rob=stats_out[ds]
    def pair(a,b,col):
        x=m[(m.method==a[0])&(m.param==a[1])].set_index("seed")[col]; y=m[(m.method==b[0])&(m.param==b[1])].set_index("seed")[col]
        d=(x-y).dropna(); return d.mean(), ci(d)
    for col in ["AUC","max_risk","EO","link_top1"]:
        mu,c=pair(("DAM","tau=0.25"),("DAM-S","tau=0.25"),col); txt.append(f"{ds} DAM-DAMS tau.25 {col}: {mu:.3f}±{c:.3f}")
        mu,c=pair(("DAM","tau=0.4"),("DAM-S","tau=0.4"),col); txt.append(f"{ds} DAM-DAMS tau.4 {col}: {mu:.3f}±{c:.3f}")
        mu,c=pair(("DAM","tau=0.25"),("Uniform","t=1.0"),col); txt.append(f"{ds} DAM.25-Unif1 {col}: {mu:.3f}±{c:.3f}")
        mu,c=pair(("DAM","tau=0.25"),("Local-DP","eps=8"),col); txt.append(f"{ds} DAM.25-LDP8 {col}: {mu:.3f}±{c:.3f}")
out["paired"]="\n".join(txt)
# satisfaction including flagged
txt=[]
for ds,name in DS:
    m,agg,rob=stats_out[ds]
    for v in ["DAM","DAM-S"]:
        for t in TAUS:
            tot=ok=flag=0
            for f in glob.glob(f"{R}/{ds}/dam_seed*_{v}_tau{t}.json"):
                seed=int(f.split("dam_seed")[1].split("_")[0]); j=json.load(open(f))
                d=rob[(rob.method==v)&(rob.param==f"tau={t}")&(rob.seed==seed)]
                for _,r in d.iterrows():
                    tot+=1
                    if r.risk<=t: ok+=1
                    elif r.attr in j["infeasible"]: flag+=1
            txt.append(f"{ds} {v} tau={t}: held-out satisfied {ok}/{tot}, violated-but-flagged {flag}, silent violations {tot-ok-flag}")
out["sat"]="\n".join(txt)
json.dump(out,open(os.path.join(OUT,"latex_tables.json"),"w"),indent=1)
# ---------- figure: AUC vs max risk
plt.rcParams.update({"font.family":"serif","font.size":7})
fig,axes=plt.subplots(1,3,figsize=(7.0,2.2))
plt.rcParams.update({"font.size":7})
for ax,(ds,name) in zip(axes,DS):
    m,agg,rob=stats_out[ds]
    mu=agg.xs("mean",axis=1,level=1)
    def curve(meth,lab,st,col):
        d=mu.loc[meth]; ax.plot(d.max_risk,d.AUC,st,color=col,label=lab,ms=3.5,lw=1)
    curve("Uniform","Uniform ($t$ grid)","-o","#d69e2e"); curve("Local-DP","Local DP ($\\varepsilon$ grid)","-s","#c05621")
    for (meth,par),lab,mk,col in [(("NSGA-III-3obj","selected"),"Optimized (NSGA-III)","D","#2b6cb0"),(("DAM-S","tau=0.25"),"DAM-S","v","#805ad5"),(("DAM-S","tau=0.4"),None,"v","#805ad5"),(("DAM","tau=0.25"),"DAM","*","#2f855a"),(("DAM","tau=0.4"),None,"*","#2f855a"),(("Raw","-"),"Raw","x","black")]:
        d=mu.loc[(meth,par)]; ax.plot(d.max_risk,d.AUC,mk,color=col,label=lab,ms=7 if mk=="*" else 4.5)
    for t in TAUS: ax.axvline(t,color="grey",lw=.6,ls=":")
    ax.set_title(name,fontsize=8); ax.set_xlabel("max attribute risk (held-out, $\\downarrow$)",fontsize=6.5); ax.grid(alpha=.3,lw=.4); ax.tick_params(labelsize=6)
axes[0].set_ylabel("AUC (test on real, $\\uparrow$)",fontsize=6.5)
h,l=axes[0].get_legend_handles_labels()
fig.legend(h,l,loc="lower center",ncol=7,fontsize=6,frameon=False,bbox_to_anchor=(0.5,0.0))
fig.subplots_adjust(left=0.07,right=0.99,top=0.9,bottom=0.3,wspace=0.28)
plt.savefig(os.path.join(OUT,"tradeoff_dam.pdf")); plt.savefig(os.path.join(OUT,"tradeoff_dam.png"),dpi=160)
print(out["sat"]); print(out["paired"])
