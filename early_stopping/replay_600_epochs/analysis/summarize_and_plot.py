"""Verify and summarize the exported 600-epoch aggregate records; regenerate figures.
Run from any directory with Python 3, NumPy, pandas and Matplotlib.
No private patient data, GPU, or model weights are required for this script.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
ATTACKS = ["A1 loss","A2 confidence","A2 neg. entropy","A3 stability","A4 momentum cosine","A4 baseline: -grad norm"]
METRICS = ["a1_loss","a4_gradnorm","member_dice","nonmember_dice"]
PLAN = {250,300,350,400,450,500,550,600}
COLORS = ["#0072B2","#D55E00","#009E73"]
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "figure.dpi":150,"savefig.dpi":240,"axes.grid":True,
                     "grid.alpha":.18,"axes.axisbelow":True})
vs, attacks, pairs, summaries, direction = [], [], [], [], []
for s in (1,2,3):
    val = SOURCE / f"results/validation_split{s}_600ep_v1"
    mia = SOURCE / f"results/mia_split{s}_600ep_test41_v1/results/d1_split{s}_600ep_v1"
    v = pd.read_csv(val/"validation_dice.csv")
    a = pd.read_csv(mia/"attack_summary.csv")
    b = pd.read_csv(mia/"paired_bootstrap.csv")
    r = json.loads((val/"early_stopping_selection.json").read_text())
    assert list(v.columns)==["epoch","validation_mean_dice"]
    assert v.epoch.tolist()==list(range(25,601,25))
    assert v.validation_mean_dice.between(0,1).all()
    best, selected, bad, trigger = -np.inf, None, 0, None
    for e,d in v.itertuples(index=False):
        if d>best+.005:
            best, selected, bad = d,e,0
        else:
            bad+=1
        if bad==3:
            trigger=e
            break
    assert (selected,trigger,600)==(r["selected_epoch"],r["stop_trigger_epoch"],r["comparison_epoch"])
    assert np.isclose(best,r["selected_validation_dice"],atol=1e-12,rtol=0)
    expected=PLAN|{selected,trigger}
    assert len(a)==54 and set(a.epoch)==expected
    assert not a.duplicated(["epoch","attack"]).any()
    assert all(set(g.attack)==set(ATTACKS) for _,g in a.groupby("epoch"))
    assert (a.n_members==51).all() and (a.n_non_members==41).all()
    for col in ["auc","auc_ci_lo","auc_ci_hi","tpr_at_fpr5","tpr_at_fpr10"]:
        assert a[col].between(0,1).all()
    assert (a.auc_ci_lo<=a.auc).all() and (a.auc<=a.auc_ci_hi).all()
    assert (a.tpr_at_fpr5<=a.tpr_at_fpr10).all()
    assert len(b)==8 and set(b.early_epoch)=={selected,300} and set(b.late_epoch)=={600}
    assert not b.duplicated(["early_epoch","metric"]).any()
    assert all(set(g.metric)==set(METRICS) for _,g in b.groupby("early_epoch"))
    assert np.isfinite(b.select_dtypes("number")).all().all()
    assert np.allclose(b.late_value-b.early_value,b.delta_late_minus_early,atol=1e-12,rtol=0)
    assert (b.ci_lo<=b.ci_hi).all()
    for row in b.itertuples():
        assert row.bootstrap_reps==(3000 if row.metric.startswith("a") else 5000)
        if row.metric.startswith("a"):
            label=ATTACKS[0] if row.metric=="a1_loss" else ATTACKS[-1]
            for ep,value in [(row.early_epoch,row.early_value),(600,row.late_value)]:
                agg=a.loc[(a.epoch==ep)&(a.attack==label),"auc"].item()
                assert abs(agg-value)<=.00050001
    q=b[b.early_epoch==selected].set_index("metric")
    d={"split":s,"selected_epoch":selected,"stop_trigger_epoch":trigger,
       "validation_dice_selected":best,"validation_dice_600":v.iloc[-1].validation_mean_dice,
       "global_validation_max_epoch":int(v.loc[v.validation_mean_dice.idxmax(),"epoch"]),
       "global_validation_max_dice":v.validation_mean_dice.max(),
       "hypothetical_fraction_training_steps_saved":(600-trigger)/600}
    for m in METRICS:
        for k in ["early_value","late_value","delta_late_minus_early","ci_lo","ci_hi"]:
            d[f"{m}_{k}"]=q.loc[m,k]
    for k in ["early_value","late_value"]:
        d[f"gap_{k}"]=q.loc["member_dice",k]-q.loc["nonmember_dice",k]
    d["gap_reduction"]=d["gap_late_value"]-d["gap_early_value"]
    for ep,k in [(selected,"selected"),(600,"600")]:
        d[f"grad_tpr_at_fpr5_{k}"]=a.loc[(a.epoch==ep)&(a.attack==ATTACKS[-1]),"tpr_at_fpr5"].item()
        for row in a[(a.epoch==ep)&(a.attack=="A4 momentum cosine")].itertuples():
            direction.append({"split":s,"epoch":ep,"raw_auc":row.auc,"symmetric_auc_descriptive":max(row.auc,1-row.auc)})
    summaries.append(d)
    vs.append(v.assign(split=s))
    attacks.append(a.assign(split=s))
    pairs.append(b.assign(split=s,comparison=np.where(b.early_epoch==selected,"selected_vs_600","300_vs_600")))
V,A,B,S=pd.concat(vs,ignore_index=True),pd.concat(attacks,ignore_index=True),pd.concat(pairs,ignore_index=True),pd.DataFrame(summaries)
V.to_csv(RESULTS/"validation_all.csv",index=False)
A.to_csv(RESULTS/"all_attack_scores_aggregate.csv",index=False)
B.to_csv(RESULTS/"paired_bootstrap_summary.csv",index=False)
S.to_csv(RESULTS/"privacy_utility_tradeoff.csv",index=False)
pd.DataFrame(direction).to_csv(RESULTS/"momentum_direction_diagnostic.csv",index=False)

def save(fig,name):
    fig.savefig(FIGURES/(name+".png"),bbox_inches="tight",facecolor="white")
    fig.savefig(FIGURES/(name+".svg"),bbox_inches="tight",facecolor="white")
    plt.close(fig)

# 1. Validation trajectories; distinct markers for selected vs trigger
fig,axs=plt.subplots(1,3,figsize=(12,3.5),sharey=True,layout="constrained")
for s,ax in enumerate(axs,1):
    v=V[V.split==s]; r=S[S.split==s].iloc[0]
    ax.plot(v.epoch,v.validation_mean_dice,color=COLORS[s-1],lw=1.8)
    ax.scatter(r.selected_epoch,r.validation_dice_selected,marker="o",s=55,color=COLORS[s-1],label="Selected",zorder=5)
    ax.axvline(r.stop_trigger_epoch,color="#555555",ls="--",label="Trigger")
    ax.set(title=f"Split {s}: select {int(r.selected_epoch)}, trigger {int(r.stop_trigger_epoch)}",xlabel="Epoch",ylim=(0,.85),xticks=[0,150,300,450,600])
axs[0].set_ylabel("Validation foreground Dice")
axs[0].legend(loc="lower right",fontsize=8)
fig.suptitle("Validation trajectories and retrospective early stopping",fontweight="bold")
save(fig,"01_validation_trajectories")

# 2. Primary attack trajectories, actual numeric epoch spacing.
fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True,layout="constrained")
for ax,label,title in zip(axs,[ATTACKS[0],ATTACKS[-1]],["Loss-based attack","Negative gradient norm"]):
    for s,c in enumerate(COLORS,1):
        a=A[(A.split==s)&(A.attack==label)].sort_values("epoch")
        r=S[S.split==s].iloc[0]
        ax.plot(a.epoch,a.auc,"o-",color=c,label=f"Split {s}",ms=4)
        ax.scatter(r.selected_epoch,a.loc[a.epoch==r.selected_epoch,"auc"],s=95,facecolors="none",edgecolors=c,lw=1.8)
    ax.axhline(.5,color="gray",ls=":",label="Chance")
    ax.set(title=title,xlabel="Epoch",ylim=(.45,1.025))
axs[0].set_ylabel("ROC AUC")
axs[1].legend(loc="lower right",fontsize=8)
fig.suptitle("Membership leakage over extended training (rings: selected checkpoints)",fontweight="bold")
save(fig,"02_primary_attack_trajectories")

# 3. Main sharing figure: all four paired metrics (includes member Dice).
fig,axs=plt.subplots(1,4,figsize=(13,3.6),layout="constrained")
for ax,m,title in zip(axs,METRICS,["Loss MIA AUC","Gradient-norm MIA AUC","Member Dice","Non-member Dice"]):
    q=B[(B.comparison=="selected_vs_600")&(B.metric==m)].sort_values("split")
    for y,(_,r),c in zip([3,2,1],q.iterrows(),COLORS):
        d=r.delta_late_minus_early
        ax.errorbar(d,y,xerr=[[d-r.ci_lo],[r.ci_hi-d]],fmt="o",color=c,capsize=4)
        ax.annotate(f"{d:.4f}",(d,y),xytext=(0,9),textcoords="offset points",ha="center",fontsize=8)
    ax.axvline(0,color="#444444",ls="--",lw=1)
    ax.set(yticks=[3,2,1],yticklabels=["Split 1","Split 2","Split 3"],ylim=(.6,3.6),title=title,xlabel="600 minus selected")
    if m=="a1_loss": ax.set_xlim(-.01,.14)
    elif m=="a4_gradnorm": ax.set_xlim(-.015,.28)
    else: ax.set_xlim(-.008,.08)
fig.suptitle("Early stopping: reduced attack AUC and segmentation utility\nPaired differences with individual 95% bootstrap intervals",fontweight="bold")
save(fig,"03_early_stopping_paired_effects")

# 4. Low-FPR attack performance.
fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
x=np.arange(3); w=.32
for i,(k,label,c) in enumerate([("selected","Selected checkpoint","#0072B2"),("600","Epoch 600","#D55E00")]):
    bars=ax.bar(x+(i-.5)*w,S[f"grad_tpr_at_fpr5_{k}"]*100,w,label=label,color=c)
    ax.bar_label(bars,fmt="%.1f%%",padding=3,fontsize=9)
ax.set(xticks=x,xticklabels=[f"Split {s}\nSelected: {e}" for s,e in zip(S.split,S.selected_epoch)],
       ylabel="True positive rate (%)",ylim=(0,110),title="Gradient-norm attack at reported 5% FPR")
ax.legend(loc="upper left",fontsize=9)
save(fig,"04_low_fpr_attack")

# 5. Tradeoff point estimates and generalization gap.
fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
for r,c in zip(S.itertuples(),COLORS):
    axs[0].scatter(r.nonmember_dice_delta_late_minus_early,r.a4_gradnorm_delta_late_minus_early,color=c,s=70,label=f"Split {r.split}")
    axs[0].annotate(f"S{r.split}",(r.nonmember_dice_delta_late_minus_early,r.a4_gradnorm_delta_late_minus_early),xytext=(4,7),textcoords="offset points")
axs[0].set(xlim=(0,.043),ylim=(0,.18),xlabel="Non-member Dice reduction",ylabel="Gradient-norm AUC reduction",title="Privacy–utility trade-off")
axs[1].bar(x-w/2,S.gap_early_value,w,color="#0072B2",label="Selected")
axs[1].bar(x+w/2,S.gap_late_value,w,color="#D55E00",label="Epoch 600")
axs[1].set(xticks=x,xticklabels=["Split 1","Split 2","Split 3"],ylim=(0,.22),ylabel="Member Dice minus non-member Dice",title="Generalization gap (point estimates)")
axs[1].legend(fontsize=8)
fig.suptitle("Utility cost and descriptive generalization gap",fontweight="bold")
save(fig,"05_tradeoff_and_generalization")

# 6. Include all six attack scores; raw direction preserved.
fig,axs=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True,layout="constrained")
for ax,label in zip(axs.flat,ATTACKS):
    for s,c in enumerate(COLORS,1):
        a=A[(A.split==s)&(A.attack==label)].sort_values("epoch")
        ax.plot(a.epoch,a.auc,"o-",ms=3,color=c,label=f"Split {s}")
    ax.axhline(.5,color="gray",ls=":")
    ax.set(title=label,ylim=(0,1.025),xticks=[250,350,450,550,600])
for ax in axs[1]: ax.set_xlabel("Epoch")
for ax in axs[:,0]: ax.set_ylabel("Raw ROC AUC")
axs[0,0].legend(fontsize=8)
fig.suptitle("All evaluated attack scores (no direction correction)",fontweight="bold")
save(fig,"06_all_attack_trajectories")
print("Aggregate consistency and early-stopping replay: PASS")
print(f"{len(V)} validation records, {len(A)} attack records, {len(B)} paired comparisons")
print(S[["split","selected_epoch","stop_trigger_epoch","a1_loss_delta_late_minus_early","a4_gradnorm_delta_late_minus_early","member_dice_delta_late_minus_early","nonmember_dice_delta_late_minus_early","gap_reduction"]].to_string(index=False))
