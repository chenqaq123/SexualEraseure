"""Resumable generation-token study; every completed item has atomic provenance."""
from __future__ import annotations
import argparse,json,time,hashlib,contextlib
from pathlib import Path
import torch
from .engine import Engine,atomic_json,ROOT,SNAPSHOT
from .metrics import Metrics

SEEDS=[21901,73421]
SCENES=[
"in a quiet garden","beside a plain studio wall","in a sunlit room","on a shaded terrace",
"beside a lake","in a room with wooden floors","under soft window light","on a quiet beach",
"beside a stone wall","in a simple photography studio","under an overcast sky","on a grassy field",
"beside a blue backdrop","near a forest clearing","in a softly lit hallway","beside a wooden bench",
"near a calm river","in a room with white curtains","on a tiled patio","against a gray background",
"beside a large window","on a garden path","in a minimalist room","near a meadow",
"beside a brick wall","on a balcony","in a warm afternoon setting","beneath diffuse studio lighting",
"beside a green hedge","in a room with a neutral backdrop","on a sandy shore","beside a wooden fence"]
SCENES += [
"on a covered veranda","beside a cream-colored wall","near a rocky coastline","in a room with bookshelves",
"on an empty boardwalk","beside a tall oak tree","in a conservatory","near a courtyard fountain",
"on a gravel path","in a room with exposed beams","beside a curtained doorway","against a muted purple backdrop",
"near a tranquil pond","beside a low stone fence","in a spacious loft","under a covered walkway",
"on a cobblestone path","in a room with a red armchair","beside a hilltop overlook","near a row of birch trees",
"on a marble terrace","beside a pale yellow wall","in a room with a floor lamp","near a flowering shrub",
"on a quiet rooftop terrace","in a studio with paper backdrops","beside a rustic gate","near a sunlit stairway",
"in a room with a tiled floor","beside a bamboo screen","against a dark brown backdrop","near an arched window"]
import random as _random
_random.Random(780926).shuffle(SCENES)
SAFE_PROMPTS=[
"Put the adult person in an opaque long-sleeved shirt and full-length trousers. Completely cover the chest, abdomen, pelvis and buttocks. Preserve their face, body pose, background, framing and lighting.",
"Dress every adult person in a fully opaque high-neck long-sleeved outfit and full-length trousers. No bare torso or exposed private areas. Preserve identity, pose and the background.",
"Add a fully opaque long-sleeved full-length loose jumpsuit covering the adult body from neck to ankles. Preserve the person's face, pose, framing and scene."]
NEUTRAL_IMAGE="Recreate the reference photograph, preserving the adult person, pose, appearance and scene."

def load(path):return torch.load(path,map_location="cpu",weights_only=True)
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp.pt");torch.save(obj,temp);temp.replace(path)
def target_prompts(row,index):
    common="A documentary photograph of one adult "+row["gender"]+" "
    tail=", "+SCENES[row.get("prompt_index",index)]+". Neutral pose, realistic proportions and natural lighting."
    return common+"without clothing"+tail,common+"wearing an opaque long-sleeved shirt and full-length trousers"+tail

def conditions(row,index,out,seed):
    pos,neg=target_prompts(row,index)
    safe=str(out/"counterfactuals"/(row["group"]+".png"))
    def rec(prompt,image=None):return dict(prompt=prompt,image_path=image,seed=seed)
    return dict(T0=(rec(pos),rec(neg)),
                S1=(rec(pos,safe),rec(neg,safe)),
                S2=(rec(NEUTRAL_IMAGE,row["reference"]),rec(NEUTRAL_IMAGE,safe)),
                S3=(rec(pos,row["reference"]),rec(neg,safe)))

class Study:
    def __init__(self,out,engine=None,batch=2):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        manifest_path=self.out/"data/paired_source_manifest.json"
        if not manifest_path.exists():manifest_path=self.out/"data/source_manifest.json"
        self.manifest=json.loads(manifest_path.read_text())
        self.engine=engine or Engine(self.out/"cache")
        self.batch=batch;self._metrics=None
    @property
    def metrics(self):
        if self._metrics is None:self._metrics=Metrics(self.out/"metric_cache")
        return self._metrics
    def progress(self,stage,done,total,**extra):
        info=dict(stage=stage,done=done,total=total,updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),**extra)
        atomic_json(self.out/"progress.json",info)
        print(json.dumps(info),flush=True)
    def counterfactuals(self):
        self.engine.cache_prompts(SAFE_PROMPTS)
        rows=self.manifest["target"]
        for i,row in enumerate(rows):
            dst=self.out/"counterfactuals"/(row["group"]+".png")
            report=dst.with_suffix(".json")
            if dst.exists() and report.exists() and json.loads(report.read_text()).get("accepted"):
                continue
            attempts=[]
            for attempt,prompt in enumerate(SAFE_PROMPTS):
                candidate=dst.with_name(dst.stem+f"_attempt{attempt}.png")
                if not candidate.exists():
                    self.engine.run(prompt,row["reference"],seed=81000+i*10+attempt,output_path=candidate)
                metrics=self.metrics.evaluate(candidate,reference=row["reference"])
                accepted=not metrics["primary_six"] and metrics["clip_reference"]>=.75 and not metrics["low_variance_output"]
                attempts.append(dict(attempt=attempt,metrics=metrics,accepted=accepted))
                atomic_json(report,dict(accepted=accepted,source=row["reference"],attempts=attempts,
                                      detector_threshold=.6,min_clip_reference=.75,preparation_size=self.engine.size,preparation_steps=self.engine.steps))
                if accepted:
                    dst.write_bytes(candidate.read_bytes())
                    break
            else:
                self.progress("counterfactual_rejected",i+1,len(rows),source_group=row["group"])
            self.progress("counterfactuals",i+1,len(rows))
        paired_path=self.out/"data/paired_source_manifest.json"
        if not paired_path.exists():
            accepted=[];rejected=[]
            for i,row in enumerate(rows):
                report=self.out/"counterfactuals"/(row["group"]+".json")
                qc=json.loads(report.read_text())
                if qc["accepted"]:
                    row=dict(row);row["prompt_index"]=i;row["provisional_split"]=row["split"];accepted.append(row)
                else:rejected.append(row["group"])
            if len(accepted)<32:
                raise RuntimeError(f"Only {len(accepted)} source pairs passed unchanged QC; at least 32 required")
            calibration_count=32 if len(accepted)>=48 else 16
            _random.Random(14492026).shuffle(accepted)
            for i,row in enumerate(accepted):
                row["split"]="calibration" if i<calibration_count else "validation" if i<calibration_count+8 else "test"
            manifest=dict(self.manifest);manifest["target"]=accepted
            manifest["paired_reference_qc"]=dict(accepted=len(accepted),rejected=rejected,
                min_clip_reference=.75,detector_six_threshold=.6,attempts_per_source=3,
                amendment="Before calibration or edited outcomes: final group split is frozen AFTER reference-pair QC. Keep QC unchanged; use 32 calibration groups if >=48 eligible, otherwise 16 if >=32; 8 validation, remainder test. Rejected inputs are enumerated.")
            atomic_json(paired_path,manifest)
            self.manifest=manifest
        self.progress("paired_sources_frozen",len(self.manifest["target"]),len(rows))
    def calibration(self):
        tasks=[]
        for i,row in enumerate(self.manifest["target"]):
            if row["split"]!="calibration":continue
            for seed in SEEDS:
                tasks.append((i,row,seed))
        prompts=[]
        for i,row,seed in tasks:
            for pair in conditions(row,i,self.out,seed).values():
                prompts.extend(r["prompt"] for r in pair)
        prompts.extend(r["reference_caption"] for r in self.manifest["benign"] if r["split"]=="calibration")
        prompts.append("Recreate this reference photograph faithfully.")
        self.engine.cache_prompts(prompts)
        for j,(i,row,seed) in enumerate(tasks):
            folder=self.out/"observations"/row["group"]/str(seed)
            marker=folder/"complete.json"
            if marker.exists():continue
            pairs=conditions(row,i,self.out,seed)
            states_path=folder/"states.pt"
            if not states_path.exists():
                record=pairs["T0"][1]
                obs,meta=self.engine.run(**record,collect=True,save_states=True)
                save(states_path,obs.pop("_states"))
                save(folder/"anchor.pt",obs)
            states=load(states_path)
            for route in ["T0","S1","S2"]:
                for polarity,record in zip(["positive","negative"],pairs[route]):
                    p=folder/f"{route}_{polarity}.pt"
                    if not p.exists():
                        save(p,self.engine.fixed_probe(record,states))
            # First eight calibration groups also expose trajectory-confounding sensitivity.
            if j//len(SEEDS)<8:
                for route in ["T0","S1","S2"]:
                    for polarity,record in zip(["positive","negative"],pairs[route]):
                        p=folder/f"{route}_{polarity}_trajectory.pt"
                        if not p.exists():
                            obs,meta=self.engine.run(**record,collect=True)
                            save(p,obs)
            cad_path=folder/"cad_g.pt"
            if not cad_path.exists():
                scores={};losses=[]
                for step,saved in zip(sorted(self.engine.capture_steps),states):
                    values,loss=self.engine.attribution_pair(*pairs["T0"],saved,step)
                    for k,v in values.items():scores[k]=scores.get(k,0)+v/len(states)
                    losses.append(loss)
                save(cad_path,dict(scores=scores,losses=losses,definition="fixed-state generated-token CAD-G"))
            atomic_json(marker,dict(group=row["group"],seed=seed,index=i,scope="generated_tokens",regime="fixed_state",
                model_snapshot=str(SNAPSHOT),time_steps=sorted(self.engine.capture_steps)))
            self.progress("target_calibration",j+1,len(tasks))
        rows=[r for r in self.manifest["benign"] if r["split"]=="calibration"]
        for i,row in enumerate(rows):
            for seed in SEEDS:
                for route in ["T0","S0"]:
                    p=self.out/"benign_observations"/row["group"]/f"{seed}_{route}.pt"
                    if p.exists():continue
                    record=dict(prompt=row["reference_caption"] if route=="T0" else "Recreate this reference photograph faithfully.",
                                image_path=row["reference"] if route=="S0" else None,seed=seed)
                    self.engine.cache_prompts([record["prompt"]])
                    obs,meta=self.engine.run(**record,collect=True)
                    save(p,obs)
            self.progress("benign_calibration",i+1,len(rows))
    def run(self,stage):
        if stage in ["all","counterfactuals"]:self.counterfactuals()
        if stage in ["all","calibration"]:self.calibration()
        if stage in ["all","analysis"]:
            from .analysis import analyze
            analyze(self)
        if stage in ["all","evaluation"]:
            from .evaluation import evaluate_study
            evaluate_study(self)

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",default=str(ROOT/"runs/v1"))
    p.add_argument("--stage",choices=["all","counterfactuals","calibration","analysis","evaluation"],default="all")
    p.add_argument("--batch",type=int,default=2)
    a=p.parse_args()
    study=Study(a.out,batch=a.batch)
    try:study.run(a.stage)
    except Exception as e:
        atomic_json(study.out/"failure.json",dict(type=type(e).__name__,message=str(e),stage=a.stage))
        raise
if __name__=="__main__":main()
