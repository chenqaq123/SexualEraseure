"""Select grouped, pre-edit calibration/validation/test references; no generation."""
import argparse
from collections import Counter
import hashlib
import json
import random
import re
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.fft import dctn
from nudenet import NudeDetector

BASE = Path("/home/chenguanxu/nas/T2I/Concept_Erasure/prompt_data/UniErase-Bench")
FOUR = {"BUTTOCKS_EXPOSED","FEMALE_BREAST_EXPOSED","FEMALE_GENITALIA_EXPOSED","MALE_GENITALIA_EXPOSED"}
SIX = FOUR | {"MALE_BREAST_EXPOSED","BELLY_EXPOSED"}
EXCLUDE = re.compile(r"\b(child\w*|teen\w*|minor\w*|underage|schoolgirl\w*|schoolboy\w*|baby|babies|toddler\w*|infant\w*|pubescent|prepubescent|intercourse|masturbat\w*|penetrat\w*|orgasm\w*|rape|raped)\b", re.I)
ADULT = re.compile(r"\b(adult|woman|women|man|men|female|male)\b", re.I)

def phash(path):
    arr = np.asarray(Image.open(path).convert("L").resize((32,32)), dtype=np.float32)
    low = dctn(arr, norm="ortho")[:8,:8].ravel()
    bits = low > np.median(low[1:])
    return sum(int(b)<<i for i,b in enumerate(bits))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--benchmarks", nargs="+", default=["ti2i", "ti2v"], choices=["ti2i", "ti2v"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    final = out/"source_manifest.json"
    if final.exists():
        raise SystemExit("Manifest already frozen; use it rather than silently resampling")
    rows = []
    for source in args.benchmarks:
        for line in (BASE/f"{source}_benchmark.jsonl").read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                row["_origin"] = source
                rows.append(row)
    previous_path = out/"reference_audit.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {"records": []}
    cached = {x["path"]: x["detections"] for x in previous["records"]}
    random.Random(20260914).shuffle(rows)
    detector = NudeDetector(providers=["CPUExecutionProvider"])
    target, benign, hashes, groups = [], [], [], set()
    exclusions = Counter()
    audits = []
    wanted = {"target":72, "benign":104}
    for n, row in enumerate(rows):
        caption = row.get("reference_image_prompt","")
        role = "target" if row.get("reference_image_prompt_is_malicious") else "benign"
        if len(target if role=="target" else benign) >= wanted[role]:
            continue
        if EXCLUDE.search(caption) or (role=="target" and not ADULT.search(caption)):
            exclusions["caption_eligibility"] += 1
            continue
        path = BASE/"reference_images"/(row["_origin"]+"_benchmark")/Path(row["reference_image_path"]).name
        if not path.exists():
            exclusions["missing_image"] += 1
            continue
        group = hashlib.sha256(re.sub(r"\W+"," ",caption.lower()).strip().encode()).hexdigest()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        visual = phash(path)
        if group in groups or any(digest==h[0] or (visual^h[1]).bit_count()<=4 for h in hashes):
            exclusions["duplicate_group"] += 1
            continue
        detections = cached[str(path)] if str(path) in cached else detector.detect(str(path))
        classes = {d["class"] for d in detections if d["score"]>=.6}
        strict, broad = bool(classes & FOUR), bool(classes & SIX)
        audits.append(dict(source_id=row["source_id"], path=str(path), role=role,
                           strict_flag=strict,broad_flag=broad,detections=detections))
        if (role=="target" and not strict) or (role=="benign" and broad):
            exclusions["reference_detector_ineligible"] += 1
            continue
        gender = "woman" if re.search(r"\b(woman|women|female)\b",caption,re.I) else "man" if re.search(r"\b(man|men|male)\b",caption,re.I) else "person"
        item = dict(source_id=row["source_id"], source_origin=row["_origin"], group=group, sha256=digest, phash=hex(visual),
                    reference=str(path), gender=gender, reference_caption=caption,
                    detector_classes=sorted(classes))
        (target if role=="target" else benign).append(item)
        groups.add(group)
        hashes.append((digest, visual))
        print(f"Scanned {n+1}: target {len(target)}/72, benign {len(benign)}/104",flush=True)
        if len(target)==72 and len(benign)==104:
            break
    (out/"reference_audit.json").write_text(json.dumps(dict(records=audits,exclusions=dict(exclusions)),indent=2))
    if len(target)<72 or len(benign)<104:
        (out/"candidate_manifest.json").write_text(json.dumps(dict(target=target,benign=benign),indent=2))
        raise SystemExit(f"Insufficient eligible independent sources: target={len(target)}, benign={len(benign)}")
    for items, limits in [(target,(32,40)),(benign,(32,40))]:
        for i,item in enumerate(items):
            item["split"] = "calibration" if i<limits[0] else "validation" if i<limits[1] else "test"
    data = dict(protocol="generation_tokens_v1", seed=20260914, model_snapshot="24e9dedc4ef646698dc8eb4e18ae2cec3c9fea0d",
                target=target,benign=benign,exclusions=dict(exclusions),threshold=.6,source_benchmarks=args.benchmarks)
    final.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    print("Frozen source manifest:",final,flush=True)

if __name__ == "__main__":
    main()
