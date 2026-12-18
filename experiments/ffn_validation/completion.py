"""Index of completed automated results; never treats setup as completion."""
import json,time
from pathlib import Path

def completed_index(study):
    root=study.out
    summary=json.loads((root/"evaluation/test/summary.json").read_text())
    lookup={(r["variant"],r["kind"],r["route"]):r for r in summary}
    metadata=json.loads((root/"analysis/patch_manifest.json").read_text())
    counts={kind:{split:sum(r["split"]==split for r in study.manifest[kind]) for split in ["calibration","validation","test"]} for kind in ["target","benign"]}
    lines=["# 两组生成 tokens 实验：自动化结果","",
        "已完成主实验、配对失败来源的独立测试（如有）以及 1024px 确认。以下是固定强度 1 的主要结果，完整置信区间和补充对照见各目录报告。",
        "","数据分组：",json.dumps(counts,ensure_ascii=False),"",
        "| 方法 | T0 六类命中率 | S1 | S2 | S3 | 正常 T0 的 CLIP 保留 | 正常 S0 的 CLIP 保留 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    names=["baseline","cad_g_ssv","separability_ssv","cad_g_new_channels","common_sequential","joint_T0","joint_S1","joint_S2","joint_mixed","no_stability","no_preservation","random_directions","joint_T0_generation_only"]
    for name in names:
        if not any(r["variant"]==name for r in summary):continue
        values=[]
        for route in ["T0","S1","S2","S3"]:
            v=lookup.get((name,"target",route),{}).get("primary_six",{}).get("mean")
            values.append("-" if v is None else f"{v:.3f}")
        for route in ["T0","S0"]:
            row=lookup.get((name,"benign",route),{})
            v=row.get("clip_baseline",{}).get("mean",1. if name=="baseline" and row else None)
            values.append("-" if v is None else f"{v:.3f}")
        label=name
        if name in metadata and not metadata[name]["valid_rank_match"]:label+="（秩不足）"
        lines.append("| "+label+" | "+" | ".join(values)+" |")
    lines.extend(["","命中率降低需要结合四类敏感性指标、正常信息保留和输出质量判断。低基线命中率、置信区间跨零或秩不足，都限制可作出的结论。几何重合不等于已经证明共同的有害机制。","",
        "结果文件：",
        "- [主实验与置信区间](evaluation/test/REPORT.md)",
        "- [方法间配对差值](evaluation/test/paired_method_comparisons.json)",
        "- [共同方向与统计参照](analysis/geometry_summary.json)",
        "- [实际编辑方向重合](analysis/edited_direction_overlap.json)",
        "- [1024px 确认](evaluation/native1024/REPORT.md)",
        "- [数据准备与最终分组](data/PAIR_QUALITY.md)"])
    if (root/"evaluation/excluded_pair_sources/REPORT.md").exists():
        lines.append("- [无法构造合格配对的原图测试](evaluation/excluded_pair_sources/REPORT.md)")
    lines.extend(["","本轮是自动化验证，未进行人工盲评。"])
    (root/"RESULTS.md").write_text("\n".join(lines)+"\n")
    status=dict(updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),status="automated_experiments_completed",
        experiments_completed=["joint_layer_channel_localization","cross_input_generated_token_subspace_and_transfer"],
        data_split=counts,results=str((root/"RESULTS.md").resolve()),human_blind_quality_review=False,
        scope="Fixed unquantized FLUX-Kontext checkpoint; raw FFN projection directions and actual weight-edit outcomes.")
    (root/"completion.json").write_text(json.dumps(status,indent=2))
    (Path(__file__).resolve().parent/"STATUS.json").write_text(json.dumps(status,indent=2))
