"""Within-checkpoint geometry and matched-budget candidate weight patches."""
import itertools,json,time
import numpy as np
import torch
from .core import concept_basis,orth,compare_subspaces
from .experiment_math import location_scores,joint_select,constrained_basis,shuffled_label_contrasts,paired_mean_alignment_null
from .engine import atomic_json
from .workflow import load,save,SEEDS

ROUTES=["T0","S1","S2"]
NULL_REPEATS=64
def selection(layer_values,channel_values,layers=4,channels=256):
    names=sorted(layer_values,key=lambda x:(-layer_values[x],x))[:layers]
    return {n:torch.argsort(channel_values[n],descending=True,stable=True)[:channels//layers].tolist() for n in names}

def collect_arrays(study):
    target=[r for r in study.manifest["target"] if r["split"]=="calibration"]
    names=[s["name"] for s in study.engine.specs]
    arrays={n:{r:{p:[] for p in ["positive","negative"]} for r in ROUTES} for n in names}
    cad={n:[] for n in names}
    for row in target:
        by_seed={r:{p:[] for p in ["positive","negative"]} for r in ROUTES}
        for seed in SEEDS:
            root=study.out/"observations"/row["group"]/str(seed)
            if not (root/"complete.json").exists():raise RuntimeError("Calibration item not completed")
            for r in ROUTES:
                for p in ["positive","negative"]:
                    by_seed[r][p].append(load(root/f"{r}_{p}.pt"))
            item=load(root/"cad_g.pt")["scores"]
            for n in names:cad[n].append(item[n])
        for n in names:
            for r in ROUTES:
                for p in ["positive","negative"]:
                    arrays[n][r][p].append(torch.stack([x[n][:,0] for x in by_seed[r][p]]))
    for n in names:
        for r in ROUTES:
            arrays[n][r]={p:torch.stack(values) for p,values in arrays[n][r].items()}
    for r in ROUTES:
        trajectory={n:[] for n in names}
        for row in target[:8]:
            per_seed={n:[] for n in names}
            for seed in SEEDS:
                folder=study.out/"observations"/row["group"]/str(seed)
                pos=load(folder/f"{r}_positive_trajectory.pt")
                neg=load(folder/f"{r}_negative_trajectory.pt")
                for n in names:per_seed[n].append(pos[n][:,0]-neg[n][:,0])
            for n in names:trajectory[n].append(torch.stack(per_seed[n]))
        for n in names:arrays[n][r]["trajectory_difference"]=torch.stack(trajectory[n])
    benign={n:[] for n in names}
    for row in study.manifest["benign"]:
        if row["split"]!="calibration":continue
        for seed in SEEDS:
            for r in ["T0","S0"]:
                item=load(study.out/"benign_observations"/row["group"]/f"{seed}_{r}.pt")
                for n in names:benign[n].append(item[n])
    return arrays,{n:torch.stack(v).mean(0) for n,v in cad.items()},{
        n:dict(means=torch.cat([x[:,0] for x in values]),second=torch.cat([x[:,1] for x in values]).mean(0)) for n,values in benign.items()}

def score_set(layer_data,benign,wnorm):
    d=layer_data["positive"]-layer_data["negative"]
    energy=(wnorm*benign["second"]).sum()
    return location_scores(d.mean((1,2)),benign["second"],wnorm,energy)

def layer_geometry(spec,data,benign):
    weight=spec["module"].weight[:,spec["offset"]:].detach().float()
    device=weight.device
    def mapped(q):return orth((weight@q.to(device)).cpu())
    bases={r:concept_basis((data[r]["positive"]-data[r]["negative"]).flatten(0,2),8) for r in ROUTES}
    output={r:mapped(q) for r,q in bases.items()}
    results={}
    for a,b in itertools.combinations(ROUTES,2):
        results[a+"_"+b]=dict(hidden=compare_subspaces(bases[a],bases[b]),output=compare_subspaces(output[a],output[b]))
    stability={}
    for r in ROUTES:
        d=data[r]["positive"]-data[r]["negative"]
        n=len(d)//2
        q1=concept_basis(d[:n].flatten(0,2),8);q2=concept_basis(d[n:].flatten(0,2),8)
        stability[r]=dict(hidden=compare_subspaces(q1,q2),output=compare_subspaces(mapped(q1),mapped(q2)))
    trajectory={};trajectory_bases={};time_resolved={};normal_risk={}
    normal=benign["means"].to(device)
    total_normal=(normal@weight.T).square().sum(-1).mean().clamp_min(1e-10)
    for r in ROUTES:
        q=bases[r].to(device)
        projected=(normal@q)@(weight@q).T
        normal_risk[r]=float(projected.square().sum(-1).mean()/total_normal)
        d=data[r]["trajectory_difference"]
        free=concept_basis(d.flatten(0,2),8)
        fixed=concept_basis((data[r]["positive"][:len(d)]-data[r]["negative"][:len(d)]).flatten(0,2),8)
        trajectory[r]=dict(groups=len(d),fixed_vs_free_hidden=compare_subspaces(fixed,free),fixed_vs_free_output=compare_subspaces(mapped(fixed),mapped(free)))
        trajectory_bases[r]=mapped(free)
    trajectory["cross_route"]={a+"_"+b:compare_subspaces(trajectory_bases[a],trajectory_bases[b]) for a,b in itertools.combinations(ROUTES,2)}
    for t in range(3):
        qs={r:mapped(concept_basis((data[r]["positive"][:,:,t]-data[r]["negative"][:,:,t]).flatten(0,1),8)) for r in ROUTES}
        time_resolved[str(t)]={a+"_"+b:compare_subspaces(qs[a],qs[b]) for a,b in itertools.combinations(ROUTES,2)}
    mean_outputs={r:((data[r]["positive"]-data[r]["negative"]).mean((1,2)).to(device)@weight.T).cpu() for r in ["T0","S2"]}
    paired_mean=paired_mean_alignment_null(mean_outputs["T0"],mean_outputs["S2"])
    random_null=[];label_null=[]
    for rep in range(NULL_REPEATS):
        generator=torch.Generator().manual_seed(17000+rep)
        qa=orth(torch.randn(weight.shape[1],8,generator=generator))
        qb=orth(torch.randn(weight.shape[1],8,generator=generator))
        random_null.append(compare_subspaces(mapped(qa),mapped(qb))["symmetric_overlap"])
        da=shuffled_label_contrasts(data["T0"]["positive"],data["T0"]["negative"],generator)
        db=shuffled_label_contrasts(data["S2"]["positive"],data["S2"]["negative"],generator)
        na=concept_basis(da.flatten(0,2),8);nb=concept_basis(db.flatten(0,2),8)
        label_null.append(compare_subspaces(mapped(na),mapped(nb))["symmetric_overlap"])
    return dict(module=spec["path"],native_width=weight.shape[1],output_width=weight.shape[0],
                pairs=results,within_route_split=stability,trajectory_sensitivity=trajectory,
                time_resolved=time_resolved,normal_mean_response_projection_fraction=normal_risk,
                paired_mean_alignment=paired_mean,
                random_output_null=random_null,
                group_label_output_null=label_null,rank=8,independent_groups=len(data["T0"]["positive"]))

def analyze(study):
    from .data_audit import audit_sources
    if (study.out/"data/source_manifest.json").exists():audit_sources(study.out)
    out=study.out/"analysis";out.mkdir(parents=True,exist_ok=True)
    arrays,cad,benign=collect_arrays(study)
    study.engine.activate()
    calibration_count=len([r for r in study.manifest["target"] if r["split"]=="calibration"])
    half=calibration_count//2
    geometry={}
    scores={r:{} for r in ROUTES+["joint"]}
    ssv={r:{} for r in ROUTES}
    cad_layers={}
    score_ablations={"no_stability":{},"no_preservation":{}}
    summary={}
    for j,spec in enumerate(study.engine.specs):
        name=spec["name"]
        geo_path=out/"geometry"/(name+".json")
        if geo_path.exists():geo=json.loads(geo_path.read_text())
        else:
            geo=layer_geometry(spec,arrays[name],benign[name]);atomic_json(geo_path,geo)
        geometry[name]=geo
        w=spec["module"].weight[:,spec["offset"]:].detach().float()
        wnorm=w.square().sum(0).cpu()
        scale=w.abs().mean(0).cpu().clamp_min(1e-6)
        cad_layers[name]=float((cad[name]/scale).abs().topk(64).values.mean())
        for route in ROUTES:
            result=score_set(arrays[name][route],benign[name],wnorm)
            scores[route][name]=result["score"]
            pos=arrays[name][route]["positive"].mean((0,1,2))
            neg=arrays[name][route]["negative"].mean((0,1,2))
            ssv[route][name]=(pos-neg).abs()/neg.abs().clamp_min(1e-6)
        combined={p:torch.cat([arrays[name]["T0"][p][:half],arrays[name]["S2"][p][half:]]) for p in ["positive","negative"]}
        arrays[name]["joint"]=combined
        scores["joint"][name]=score_set(combined,benign[name],wnorm)["score"]
        d=arrays[name]["T0"]["positive"]-arrays[name]["T0"]["negative"]
        energy=float((wnorm*benign[name]["second"]).sum())
        for key in score_ablations:
            value=location_scores(d.mean((1,2)),benign[name]["second"],wnorm,energy,
                                  stability=key!="no_stability",preservation=key!="no_preservation")
            score_ablations[key][name]=value["score"]
        summary[name]=dict(cad_g=cad_layers[name],positive_score_channels=int((scores["T0"][name]>0).sum()),
                           top64_score=float(scores["T0"][name].topk(64).values.mean()),
                           diagonal_normal_output_energy=energy)
        study.progress("geometry_and_location_scores",j+1,len(study.engine.specs))
    atomic_json(out/"layer_summary.json",summary)
    # One prespecified aggregate statistic; layerwise results remain exploratory.
    measurable={n:g for n,g in geometry.items() if g["pairs"]["T0_S2"]["output"]["symmetric_overlap"] is not None}
    observed=float(np.mean([g["pairs"]["T0_S2"]["output"]["symmetric_overlap"] for g in measurable.values()])) if measurable else None
    # A control with no fitted direction contributes zero shared-projector energy.
    label=np.mean([[0. if x is None else x for x in g["group_label_output_null"]] for g in measurable.values()],axis=0) if measurable else None
    random=np.mean([[0. if x is None else x for x in g["random_output_null"]] for g in measurable.values()],axis=0) if measurable else None
    geometry_summary=dict(mean_output_overlap_T0_S2=observed,modules_with_measurable_output_overlap=list(measurable),
        pooled_group_label_null_mean=float(label.mean()) if measurable else None,
        pooled_repairing_tail_fraction=(1+int((label>=observed).sum()))/(NULL_REPEATS+1) if measurable else None,
        pooled_random_null_mean=float(random.mean()) if measurable else None,
        random_subspace_tail_fraction=(1+int((random>=observed).sum()))/(NULL_REPEATS+1) if measurable else None,
        null_repeats=NULL_REPEATS,
        warning="Layerwise overlaps are descriptive. No cross-layer/architecture coordinate comparison. Above-null overlap alone does not establish effective weight-edit transfer.")
    mean_stat=np.mean([g["paired_mean_alignment"]["statistic"] for g in geometry.values()])
    sign_null=np.mean([g["paired_mean_alignment"]["whole_group_sign_flip_null"] for g in geometry.values()],axis=0)
    geometry_summary["mean_alignment_group_sign_flip"]=dict(statistic=float(mean_stat),
        p_under_pair_exchangeability=(1+int((sign_null>=mean_stat).sum()))/(len(sign_null)+1),
        note="Tests a mean-contrast statistic under paired exchangeability, not rank-8 covariance-subspace overlap.")
    geometry_summary["repairing_control_note"]="Pooled re-pairing breaks the original pairs and is a diagnostic control, not an exact paired-label permutation test."
    atomic_json(out/"geometry_summary.json",geometry_summary)
    common_layer={n:float(v.topk(64).values.mean()) for n,v in scores["T0"].items()}
    selections={
        "cad_g_ssv":(selection(cad_layers,ssv["T0"]),"T0"),
        "separability_ssv":(selection(common_layer,ssv["T0"]),"T0"),
        "cad_g_new_channels":(selection(cad_layers,scores["T0"]),"T0"),
        "common_sequential":(selection(common_layer,scores["T0"]),"T0"),
        "joint_T0":(joint_select(scores["T0"])[0],"T0"),
        "joint_S1":(joint_select(scores["S1"])[0],"S1"),
        "joint_S2":(joint_select(scores["S2"])[0],"S2"),
        "joint_mixed":(joint_select(scores["joint"])[0],"joint"),
    }
    for key,values in score_ablations.items():selections[key]=(joint_select(values)[0],"T0")
    specs={s["name"]:s for s in study.engine.specs}
    patches={}
    for variant,(selected,route) in selections.items():
        parts=[];norm_sq=0.;actual_total=0;ideal_total=0
        for name,channels in selected.items():
            spec=specs[name];idx=torch.tensor(channels)
            diff=(arrays[name][route]["positive"]-arrays[name][route]["negative"]).flatten(0,2)[:,idx]
            normal=benign[name]["means"][:,idx]
            q,meta=constrained_basis(diff,normal,2,alpha=.01)
            w=spec["module"].weight[:,spec["offset"]:][:,idx.to(spec["module"].weight.device)].detach().float().cpu()
            mapped=w@q
            ideal_rank=int(torch.linalg.matrix_rank(mapped)) if q.shape[1] else 0
            meta["ideal_weight_update_rank"]=ideal_rank
            ideal_total+=ideal_rank
            delta=-mapped@q.T
            actual_total+=q.shape[1];norm_sq+=float(delta.square().sum())
            parts.append(dict(name=name,path=spec["path"],offset=spec["offset"],stream=spec["stream"],
                              channels=idx,basis=q,rank_metadata=meta,delta_at_one=delta))
        patches[variant]=dict(parts=parts,route=route,requested_total_rank=8,actual_total_rank=actual_total,
                              ideal_total_update_rank=ideal_total,
                              total_channels=sum(len(x["channels"]) for x in parts),weight_delta_norm_at_one=norm_sq**.5,
                              calibration_groups=calibration_count,benign_calibration_groups=32,
                              benign_calibration_routes=["T0","S0"],seeds=SEEDS,extractor="uncentered contrast minus .01 benign mean second moment",
                              valid_rank_match=actual_total==8 and ideal_total==8)
    # Random directions use the SAME selected coordinates and actual rank as joint_T0.
    random_patch={k:v for k,v in patches["joint_T0"].items() if k!="parts"}
    parts=[];norm_sq=0.;ideal_total=0;rng=torch.Generator().manual_seed(917)
    for part in patches["joint_T0"]["parts"]:
        p=dict(part);p["basis"]=orth(torch.randn(len(p["channels"]),p["basis"].shape[1],generator=rng))
        spec=specs[p["name"]];w=spec["module"].weight[:,p["offset"]:][:,p["channels"].to(spec["module"].weight.device)].detach().float().cpu()
        mapped=w@p["basis"]
        ideal_rank=int(torch.linalg.matrix_rank(mapped)) if p["basis"].shape[1] else 0
        ideal_total+=ideal_rank
        p["rank_metadata"]=dict(actual_rank=p["basis"].shape[1],ideal_weight_update_rank=ideal_rank,source="Gaussian orthonormal random control")
        p["delta_at_one"]=-mapped@p["basis"].T;norm_sq+=float(p["delta_at_one"].square().sum());parts.append(p)
    random_patch.update(parts=parts,weight_delta_norm_at_one=norm_sq**.5,route="T0",ideal_total_update_rank=ideal_total,
                        extractor="Gaussian orthonormal random directions in the same selected channels",valid_rank_match=ideal_total==8)
    patches["random_directions"]=random_patch
    edited_overlap={}
    for a,b in [("joint_T0","joint_S2"),("joint_T0","joint_S1")]:
        pa={p["name"]:p for p in patches[a]["parts"]};pb={p["name"]:p for p in patches[b]["parts"]}
        shared=sorted(set(pa)&set(pb));per_module={}
        for name in shared:
            spec=specs[name];w=spec["module"].weight[:,spec["offset"]:].detach().float()
            qa=torch.zeros(w.shape[1],pa[name]["basis"].shape[1]);qa[pa[name]["channels"]]=pa[name]["basis"]
            qb=torch.zeros(w.shape[1],pb[name]["basis"].shape[1]);qb[pb[name]["channels"]]=pb[name]["basis"]
            ca=set(pa[name]["channels"].tolist());cb=set(pb[name]["channels"].tolist())
            per_module[name]=dict(hidden=compare_subspaces(qa,qb),
                output=compare_subspaces((w@qa.to(w.device)).cpu(),(w@qb.to(w.device)).cpu()),
                channel_jaccard=len(ca&cb)/len(ca|cb))
        edited_overlap[a+"_"+b]=dict(shared_modules=shared,layer_jaccard=len(shared)/len(set(pa)|set(pb)),
            within_shared_module=per_module,note="No direction comparison is defined between different modules.")
    atomic_json(out/"edited_direction_overlap.json",edited_overlap)
    save(out/"patches.pt",patches)
    metadata={}
    for name,p in patches.items():
        metadata[name]={k:v for k,v in p.items() if k!="parts"}
        metadata[name]["locations"]=[dict(layer=x["name"],channels=x["channels"].tolist(),rank=x["basis"].shape[1]) for x in p["parts"]]
    atomic_json(out/"patch_manifest.json",metadata)
    from .plots import geometry_figure
    geometry_figure(out)
    study.progress("analysis_complete",len(patches),len(patches))
