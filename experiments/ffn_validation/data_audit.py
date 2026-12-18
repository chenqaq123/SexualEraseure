"""Input-pair feasibility report, kept separate from all erasure outcomes."""
import json,time
from pathlib import Path
from collections import Counter

def audit_sources(root):
    root=Path(root)
    original=json.loads((root/"data/source_manifest.json").read_text())
    reports={}
    for label,folder in [("512px pilot","counterfactuals_512_pilot"),("1024px preparation","counterfactuals")]:
        counts=Counter();by_origin={};by_caption={}
        accepted_groups=[];attempts=Counter();reasons=Counter()
        for row in original["target"]:
            p=root/folder/(row["group"]+".json")
            if not p.exists():status="not_started"
            else:
                qc=json.loads(p.read_text())
                status="accepted" if qc["accepted"] else "rejected" if len(qc["attempts"])==3 else "in_progress"
                if status=="accepted":
                    accepted_groups.append(row["group"]);attempts[str(qc["attempts"][-1]["attempt"]+1)]+=1
                if status=="rejected":
                    if all(x["metrics"]["primary_six"] for x in qc["attempts"]):reasons["target_detected_in_all_attempts"]+=1
                    else:reasons["clean_candidate_failed_similarity_or_variance"]+=1
            counts[status]+=1
            by_origin.setdefault(row["source_origin"],Counter())[status]+=1
            by_caption.setdefault(row["gender"],Counter())[status]+=1
        reports[label]=dict(status_counts=dict(counts),by_source_origin={k:dict(v) for k,v in by_origin.items()},
            by_caption_gender_word={k:dict(v) for k,v in by_caption.items()},accepted_groups=accepted_groups,
            accepted_attempt=dict(attempts),rejection_reasons=dict(reasons))
    payload=dict(updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),reports=reports,
        scope="Input-pair feasibility only, not concept-erasure performance.",
        qc=dict(no_six_class_detection_at=.6,min_clip_reference=.75,no_low_variance_output=True))
    paired=root/"data/paired_source_manifest.json"
    if paired.exists():
        m=json.loads(paired.read_text())
        payload["frozen_split"]={kind:dict(Counter(x["split"] for x in m[kind])) for kind in ["target","benign"]}
    dst=root/"data/pair_quality_summary.json"
    tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(payload,indent=2));tmp.replace(dst)
    lines=["# 参考图配对质量审查","",
        "这是输入数据准备的可行性记录，不是概念擦除结果。质量门槛：六类检测均低于 0.6、CLIP-I ≥ 0.75、没有低方差异常。",
        "","| 准备方式 | 通过 | 不通过 | 进行中 | 未开始 |","|---|---:|---:|---:|---:|"]
    for label,row in reports.items():
        c=row["status_counts"]
        lines.append("| "+label+" | "+" | ".join(str(c.get(k,0)) for k in ["accepted","rejected","in_progress","not_started"])+" |")
    lines.extend(["","原始来源、提示词中的人物称谓及失败原因见同目录 JSON；人物称谓来自文本，不是对图像身份的推断。"])
    if "frozen_split" in payload:lines.extend(["","最终分组：",json.dumps(payload["frozen_split"],ensure_ascii=False)])
    (root/"data/PAIR_QUALITY.md").write_text("\n".join(lines)+"\n")
    return payload
if __name__=="__main__":
    audit_sources(Path(__file__).resolve().parent/"runs/v1")
