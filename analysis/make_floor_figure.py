import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":7.5,"font.family":"serif","axes.linewidth":0.6})
import os
R=os.environ.get("DAM_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
OUT=os.environ.get("DAM_FIGURES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")); os.makedirs(OUT, exist_ok=True)
sel=[("Raw","-","Raw release"),("NSGA-III-3obj","selected","Optimized attribute-level masking"),("Local-DP","eps=1","Local DP ($\\varepsilon$=1 on QIs)")]
cols=["#9e9e9e","#2b6cb0","#c05621"]
fig,axes=plt.subplots(1,3,figsize=(7.0,2.0),gridspec_kw={"wspace":0.08})
for ax,ds,title in zip(axes,["adult","bank","compas"],["Adult","Bank Marketing","COMPAS"]):
    a=pd.read_csv(f"{R}/{ds}/attacks_by_attribute.csv",dtype={"param":str})
    r=(a.groupby(["method","param","seed","attr","scenario"]).lift.max()
         .groupby(["method","param","attr","scenario"]).agg(["mean","std"]))
    attrs=sorted(a.attr.unique())
    x=np.arange(len(attrs)); w=0.26
    for i,(m,p,lab) in enumerate(sel):
        d=r.loc[(m,p)]
        dm=[d.loc[(t,"direct"),"mean"] for t in attrs]; cm=[d.loc[(t,"corr"),"mean"] for t in attrs]
        ax.bar(x+(i-1)*w,dm,w,color=cols[i],alpha=0.35,edgecolor=cols[i],lw=0.5,label=f"{lab}: direct" )
        ax.bar(x+(i-1)*w,cm,w,color=cols[i],edgecolor="black",lw=0.3,label=f"{lab}: w/o $S'$")
    ax.set_xticks(x); ax.set_xticklabels([{"marital-status":"marital","native-country":"country","occupation":"occup.","education":"educ.","c_charge_degree":"charge","juv_fel_count":"juv.fel","priors_count":"priors","marital":"marital","housing":"housing","default":"default"}.get(t,t) for t in attrs])
    ax.set_title(title,fontsize=8); ax.tick_params(axis="x",labelsize=6.2,rotation=35)
    if ax is not axes[0]: ax.set_yticklabels([]); ax.set_ylim(0,1.05); ax.grid(axis="y",alpha=.3,lw=.4)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Attribute inference lift")
h,l=axes[0].get_legend_handles_labels()
fig.legend(h,l,loc="lower center",ncol=3,fontsize=6.3,frameon=False,bbox_to_anchor=(0.5,0.0))
fig.subplots_adjust(left=0.07,right=0.995,top=0.9,bottom=0.33)
plt.savefig(os.path.join(OUT,"floor.pdf"),bbox_inches="tight")
plt.savefig(os.path.join(OUT,"floor.png"),dpi=160,bbox_inches="tight")
# summary table numbers
for ds in ["adult","bank","compas"]:
    m=pd.read_csv(f"{R}/{ds}/summary_mean.csv",dtype={"param":str}); c=pd.read_csv(f"{R}/{ds}/summary_ci95.csv",dtype={"param":str})
    keep=[("Raw","-"),("Uniform","t=0.5"),("Uniform","t=1.0"),("DSS-only","-"),("NSGA-III-3obj","selected"),("RandomSearch-3obj","selected"),("Local-DP","eps=1"),("Local-DP","eps=8")]
    for k in keep:
        a=m[(m.method==k[0])&(m.param==k[1])].iloc[0]; b=c[(c.method==k[0])&(c.param==k[1])].iloc[0]
        print(ds,k, " ".join(f"{x}={a[x]:.3f}±{b[x]:.3f}" for x in ["AUC","L_direct","L_corr","link_top1","EO","IL"]))
