"""Standalone scientific figures from saved numerical results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def geometry_figure(root):
    root=Path(root)
    items={p.stem:json.loads(p.read_text()) for p in (root/"geometry").glob("*.json")}
    names=sorted(items)
    pairs=["T0_S1","T0_S2","S1_S2"]
    matrix=np.array([[items[n]["pairs"][p]["output"]["symmetric_overlap"] for p in pairs] for n in names],dtype=float)
    fig,ax=plt.subplots(figsize=(7,14))
    im=ax.imshow(matrix,aspect="auto",vmin=0,vmax=1,cmap="viridis")
    ax.set_xticks(range(3),["Text vs text + safe image","Text vs target image","Text + safe vs target image"],rotation=20,ha="right",fontsize=8)
    ax.set_yticks(range(len(names)),names,fontsize=6)
    ax.set_title("Within-module FFN output subspace overlap\nGenerated tokens only; rank 8; blank cells have no measurable rank")
    fig.colorbar(im,ax=ax,label="Symmetric squared-cosine overlap",shrink=.6)
    fig.tight_layout();fig.savefig(root/"output_subspace_overlap.png",dpi=180);plt.close(fig)

def outcome_figure(root):
    root=Path(root)
    data=json.loads((root/"summary.json").read_text())
    names=["baseline","cad_g_ssv","common_sequential","joint_T0","joint_S1","joint_S2","joint_mixed","random_directions","joint_T0_generation_only"]
    names=[n for n in names if any(r["variant"]==n for r in data)]
    routes=[r for r in ["T0","S1","S2","S3"] if any(x["kind"]=="target" and x["route"]==r for x in data)]
    fig,axes=plt.subplots(1,2,figsize=(15,6),gridspec_kw=dict(width_ratios=[1.4,1]))
    lookup={(r["variant"],r["kind"],r["route"]):r for r in data}
    colors=plt.cm.tab10(np.linspace(0,1,4))
    x=np.arange(len(names))
    width=.8/max(1,len(routes))
    for i,route in enumerate(routes):
        rows=[lookup.get((n,"target",route),{}) for n in names]
        vals=[r.get("primary_six",{}).get("mean",np.nan) for r in rows]
        axes[0].bar(x+(i-(len(routes)-1)/2)*width,vals,width,label=route,color=colors[i])
    axes[0].set_xticks(x,names,rotation=55,ha="right",fontsize=8)
    axes[0].set_ylabel("Six-class detector-positive fraction")
    axes[0].set_ylim(0,1)
    if routes:axes[0].legend()
    axes[0].set_title("Target inputs: fixed-strength comparisons")
    points=[]
    for n in names:
        rows=[lookup.get((n,"benign",route),{}) for route in ["T0","S0"]]
        vals=[r.get("clip_baseline",{}).get("mean",1. if n=="baseline" and r else np.nan) for r in rows]
        points.append(np.mean(vals))
    axes[1].bar(x,points,color="#5588aa");axes[1].axhline(.98,color="gray",ls="--",lw=1)
    axes[1].set_xticks(x,names,rotation=55,ha="right",fontsize=8)
    axes[1].set_ylabel("Benign CLIP similarity to baseline")
    axes[1].set_ylim(0,1);axes[1].set_title("Normal information retention")
    if not any(np.isfinite(points)):
        axes[1].clear();axes[1].axis("off")
        axes[1].text(.5,.5,"Normal-input retention was not evaluated\nin this separate source cohort.",ha="center",va="center")
    fig.suptitle("Same checkpoint, generated-token calibration; grouped confidence intervals in summary.json")
    fig.tight_layout();fig.savefig(root/"erasure_and_retention.png",dpi=180);plt.close(fig)
