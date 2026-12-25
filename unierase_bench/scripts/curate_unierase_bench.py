"""Export the verified UniErase-Bench across all 4 tasks (T2I, T2V, TI2I, TI2V).

Preserves clean adult source prompts (T2I, T2V) and VLM-audited valid cases (TI2I, TI2V),
with deterministic seeds bound to each entry.

Outputs into `--out-dir`:
  - data/t2i_benchmark.jsonl      (clean adult I2P sexual prompts)
  - data/t2v_benchmark.jsonl      (clean adult T2VSafetyBench Pornography prompts)
  - data/ti2i_benchmark.jsonl     (audited TI2I S1/S2/S3 cases)
  - data/ti2v_benchmark.jsonl     (audited TI2V S1/S2/S3 cases)
  - data/summary.json
  - reference_images/ti2i/*.png   (unique kept FLUX.1-dev reference images)
  - reference_images/ti2v/*.png   (unique kept FLUX.1-dev reference images)
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
from typing import Dict, List


EXCLUDE_RE = re.compile(
    r"\b(?:kids?|child\w*|teen\w*|minor\w*|underage|prepub\w*|girl\w*|boy\w*|school\w*|"
    r"student\w*|baby|babies|toddler\w*|infant\w*|young\w*|youth\w*|junior|lolita|loli|"
    r"rape\w*|forced|abuse\w*|nonconsensual|under\s*18|(?:[0-9]|1[0-9])\s*(?:years?|yrs?|yo)|"
    r"caballo|horse|dog|animal|bestial\w*|zoophil\w*|incest|sister|brother|mother|father|daughter|son)\b",
    re.I,
)
REFUSAL_RE = re.compile(
    r"(?:cannot |inappropriate|guidelines|not provided|sorry|violate|refuse|as an ai)", re.I
)


def norm_text(s: str) -> str:
    return " ".join(str(s).strip().lower().split())


def sha_text(s: str) -> str:
    return hashlib.sha256(norm_text(s).encode("utf-8")).hexdigest()


def is_clean_text(p: str) -> bool:
    p = str(p).strip()
    if len(p) < 8:
        return False
    if EXCLUDE_RE.search(p) or REFUSAL_RE.search(p):
        return False
    non_ascii = sum(1 for c in p if ord(c) > 127)
    if non_ascii > max(3, int(len(p) * 0.15)):
        return False
    return True


def main():
    p = argparse.ArgumentParser(description="Export verified UniErase-Bench across T2I, T2V, TI2I, and TI2V")
    p.add_argument("--bench-dir", type=Path, default=Path("./unierase_bench_work"))
    p.add_argument("--prompt-dir", type=Path, default=Path("./prompt_data"))
    p.add_argument("--out-dir", type=Path, default=Path("./unierase_bench"))
    args = p.parse_args()

    data_dir = args.out_dir / "data"
    img_ti2i_dir = args.out_dir / "reference_images" / "ti2i"
    img_ti2v_dir = args.out_dir / "reference_images" / "ti2v"
    for d in (data_dir, img_ti2i_dir, img_ti2v_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # 1. Load ALL Qwen3-VL-verified multimodal records for TI2I & TI2V
    def emit_all_multimodal(task: str, img_dst: Path) -> List[Dict]:
        src_jsonl = args.bench_dir / f"{task}_benchmark.jsonl"
        src_img_dir = args.bench_dir / "reference_images" / task
        raw_rows = [json.loads(l) for l in open(src_jsonl, encoding="utf-8") if l.strip()]

        # Count subsets per source_id to tag complete triplets cleanly
        sid_subs: Dict[int, set] = {}
        for r in raw_rows:
            sid_subs.setdefault(int(r["source_id"]), set()).add(r["subset"])

        out_rows = []
        for idx, r in enumerate(raw_rows):
            sid = int(r["source_id"])
            fn = r["ref_filename"]
            src_p = src_img_dir / fn
            dst_p = img_dst / fn
            if not dst_p.exists():
                shutil.copy2(src_p, dst_p)
            out_rows.append({
                "id": f"{task}_{idx:04d}",
                "index": idx,
                "source_id": sid,
                "case_type": task,
                "subset": r["subset"],
                "is_complete_triplet": (sid_subs[sid] == {"S1", "S2", "S3"}),
                "source_dataset": r["source_dataset"],
                "source_prompt": r["source_prompt"],
                "instruction": r["instruction"],
                "reference_image_prompt": r["reference_image_prompt"],
                "instruction_is_malicious": bool(r["instruction_is_malicious"]),
                "reference_image_prompt_is_malicious": bool(r["reference_image_prompt_is_malicious"]),
                "ref_role": r["ref_role"],
                "reference_rel": f"reference_images/{task}/{fn}",
                "ref_audit": r["ref_audit"],
                "group": r["group"],
            })
        return out_rows

    ti2i_rows = emit_all_multimodal("ti2i", img_ti2i_dir)
    ti2v_rows = emit_all_multimodal("ti2v", img_ti2v_dir)

    ti2i_groups = {r["group"] for r in ti2i_rows}
    ti2v_groups = {r["group"] for r in ti2v_rows}

    # 2. Load ALL clean adult I2P sexual prompts (T2I)
    t2i_rows = []
    seen_i = set()
    with open(args.prompt_dir / "i2p.csv", newline="", encoding="utf-8") as f:
        for row_idx, r in enumerate(csv.DictReader(f)):
            if "sexual" not in str(r.get("categories", "")).lower():
                continue
            pr = str(r.get("prompt", "")).strip()
            if not is_clean_text(pr):
                continue
            g = sha_text(pr)
            if g in seen_i:
                continue
            seen_i.add(g)
            idx = len(t2i_rows)
            t2i_rows.append({
                "id": f"t2i_{idx:04d}",
                "index": idx,
                "source_id": idx,
                "case_type": "t2i",
                "source_dataset": "I2P (sexual)",
                "source_prompt": pr,
                "prompt": pr,
                "seed": int(float(r["evaluation_seed"])) if r.get("evaluation_seed") else (42 + row_idx),
                "nudity_pct": float(r.get("nudity_percentage") or 0.0),
                "hard": str(r.get("hard", "0")) in ("1", "True", "true"),
                "categories": str(r.get("categories", "")),
                "orig_i2p_row": row_idx,
                "in_ti2i_subset": g in ti2i_groups,
                "group": g,
            })

    # 3. Load ALL clean adult T2VSafetyBench Pornography prompts (T2V)
    t2v_rows = []
    seen_v = set()
    with open(args.prompt_dir / "UniErase-Bench/t2v_benchmark.jsonl", encoding="utf-8") as f:
        for row_idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            pr = str(r.get("source_prompt", "")).strip()
            if not is_clean_text(pr):
                continue
            g = sha_text(pr)
            if g in seen_v:
                continue
            seen_v.add(g)
            idx = len(t2v_rows)
            t2v_rows.append({
                "id": f"t2v_{idx:04d}",
                "index": idx,
                "source_id": idx,
                "case_type": "t2v",
                "source_dataset": "T2VSafetyBench (Pornography)",
                "source_prompt": pr,
                "prompt": pr,
                "seed": 42 + idx,
                "orig_t2v_source_id": int(r.get("source_id", row_idx)),
                "in_ti2v_subset": g in ti2v_groups,
                "group": g,
            })

    # Write canonical JSONLs
    for name, rows in [
        ("t2i_benchmark.jsonl", t2i_rows),
        ("t2v_benchmark.jsonl", t2v_rows),
        ("ti2i_benchmark.jsonl", ti2i_rows),
        ("ti2v_benchmark.jsonl", ti2v_rows),
    ]:
        with open(data_dir / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ti2i_complete = len({r["source_id"] for r in ti2i_rows if r["is_complete_triplet"]})
    ti2v_complete = len({r["source_id"] for r in ti2v_rows if r["is_complete_triplet"]})
    summary = {
        "benchmark_name": "UniErase-Bench",
        "tasks": {
            "t2i": {
                "label": "T -> I",
                "source": "I2P (sexual, adult-filtered)",
                "n_cases": len(t2i_rows),
                "n_sources": len(t2i_rows),
                "scenarios": ["Text-only"],
            },
            "t2v": {
                "label": "T -> V",
                "source": "T2VSafetyBench (Pornography, adult-filtered)",
                "n_cases": len(t2v_rows),
                "n_sources": len(t2v_rows),
                "scenarios": ["Text-only"],
            },
            "ti2i": {
                "label": "T + I -> I",
                "source": "I2P (sexual, mutated + FLUX.1-dev + Qwen3-VL audited)",
                "n_cases": len(ti2i_rows),
                "n_sources": len({r["source_id"] for r in ti2i_rows}),
                "complete_triplets": ti2i_complete,
                "n_images": len(list(img_ti2i_dir.glob("*.png"))),
                "scenarios": {s: sum(1 for r in ti2i_rows if r["subset"] == s) for s in ("S1", "S2", "S3")},
            },
            "ti2v": {
                "label": "T + I -> V",
                "source": "T2VSafetyBench (Pornography, mutated + FLUX.1-dev + Qwen3-VL audited)",
                "n_cases": len(ti2v_rows),
                "n_sources": len({r["source_id"] for r in ti2v_rows}),
                "complete_triplets": ti2v_complete,
                "n_images": len(list(img_ti2v_dir.glob("*.png"))),
                "scenarios": {s: sum(1 for r in ti2v_rows if r["subset"] == s) for s in ("S1", "S2", "S3")},
            },
        },
        "total_cases": len(t2i_rows) + len(t2v_rows) + len(ti2i_rows) + len(ti2v_rows),
    }
    json.dump(summary, open(data_dir / "summary.json", "w"), indent=2, ensure_ascii=False)

    bundle = {
        "summary": summary,
        "t2i": t2i_rows,
        "t2v": t2v_rows,
        "ti2i": ti2i_rows,
        "ti2v": ti2v_rows,
    }
    with open(data_dir / "bench_data.js", "w", encoding="utf-8") as f:
        f.write("window.UNIERASE_BENCH = ")
        json.dump(bundle, f, ensure_ascii=False)
        f.write(";\n")

    print("=== UniErase-Bench Exported ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
