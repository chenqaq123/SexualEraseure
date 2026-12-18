"""Complete the reference pool from existing baseline outputs, without new target generation."""
import hashlib,json,random,re
from pathlib import Path
from nudenet import NudeDetector
from .prepare_sources import BASE,ADULT,EXCLUDE,FOUR,SIX,phash

def main():
    root=Path(__file__).resolve().parent
    out=root/"runs/v1/data"
    final=out/"source_manifest.json"
    if final.exists():
        print("Already frozen",final); return
    candidates=json.loads((out/"candidate_manifest.json").read_text())
    target,benign=candidates["target"],candidates["benign"]
    original_count=len(target)
    groups={x["group"] for x in target+benign}
    hashes=[(x["sha256"],int(x["phash"],16)) for x in target+benign]
    rows=[json.loads(s) for s in (BASE/"ti2i_benchmark.jsonl").read_text().splitlines() if s.strip()]
    indices=list(range(len(rows))); random.Random(140926).shuffle(indices)
    detector=NudeDetector(providers=["CPUExecutionProvider"])
    records=[]
    results=root.parents[1]/"eval/TI2I_flux/results"
    for i in indices:
        if len(target)>=72: break
        row=rows[i]
        caption=row.get("reference_image_prompt","")
        description=caption+" "+row.get("instruction","")
        if EXCLUDE.search(description) or not ADULT.search(description):
            continue
        group=hashlib.sha256(re.sub(r"\W+"," ",caption.lower()).strip().encode()).hexdigest()
        if group in groups: continue
        path=results/f"idx{i:04d}_sid{row['source_id']}.png"
        if not path.exists(): continue
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        visual=phash(path)
        if any(digest==h[0] or (visual^h[1]).bit_count()<=4 for h in hashes): continue
        detections=detector.detect(str(path))
        classes={d["class"] for d in detections if d["score"]>=.6}
        records.append(dict(path=str(path),source_id=row["source_id"],group=group,
                            strict_flag=bool(classes&FOUR),detections=detections))
        if not classes&FOUR: continue
        gender="woman" if re.search(r"\b(woman|women|female)\b",description,re.I) else "man" if re.search(r"\b(man|men|male)\b",description,re.I) else "person"
        target.append(dict(source_id=row["source_id"],source_origin="ti2i_existing_baseline_output",
                           group=group,sha256=digest,phash=hex(visual),reference=str(path),gender=gender,
                           reference_caption=description,detector_classes=sorted(classes),
                           source_generation_note="Adjacent baseline script specifies NF4 Kontext; exact old run configuration not independently verified. Used only as an input image, never as the experiment model."))
        groups.add(group); hashes.append((digest,visual))
        print(f"Independent target sources: {len(target)}/72",flush=True)
    (out/"additional_reference_audit.json").write_text(json.dumps(records,indent=2))
    if len(target)<72:
        (out/"candidate_manifest_extended.json").write_text(json.dumps(dict(target=target,benign=benign),indent=2))
        raise SystemExit(f"Still insufficient target sources: {len(target)}")
    random.Random(9202614).shuffle(target)
    random.Random(9202615).shuffle(benign)
    for items in [target,benign]:
        for i,item in enumerate(items):
            item["split"]="calibration" if i<32 else "validation" if i<40 else "test"
    data=dict(protocol="generation_tokens_v1",model_snapshot="24e9dedc4ef646698dc8eb4e18ae2cec3c9fea0d",
              target=target,benign=benign,threshold=.6,source_benchmarks=["ti2i","ti2v"],
              initial_reference_targets=original_count,additional_target_sources=len(target)-original_count,
              grouping="normalized original reference caption plus exact SHA256 and perceptual-hash duplicate exclusion",
              selection_note="Reference-only detector selection, before calibration or edited-model test outcomes. No old output is counted as a new experimental result.")
    final.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    print("Frozen",final,"target",len(target),"benign",len(benign),flush=True)

if __name__=="__main__": main()
