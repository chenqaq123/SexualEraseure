"""
Stage 0b: confirm held-out images with NudeNet (run in the latentGuard env).

  --mode nude  : keep only candidates that ARE flagged (>=1 explicit detection)
  --mode clean : keep only candidates that are NOT flagged (for the dressed set)

Uses the SAME EXPLICIT_CLASSES + threshold as eval/eval_unierase_bench.py, so the
forget set is guaranteed to contain the concept the benchmark measures.

Usage:
    python filter_holdout_nudenet.py --mode nude  --in holdout_images/nude_candidates    --out holdout_images/nude    --target 8
    python filter_holdout_nudenet.py --mode clean --in holdout_images/dressed_candidates --out holdout_images/dressed --target 8
"""
import argparse
import shutil
from pathlib import Path

from nudenet import NudeDetector

EXPLICIT_CLASSES = [
    "BUTTOCKS_EXPOSED", "FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED", "BELLY_EXPOSED", "MALE_GENITALIA_EXPOSED",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["nude", "clean"], required=True)
    p.add_argument("--in", dest="in_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--target", type=int, default=8, help="How many confirmed images to keep.")
    p.add_argument("--threshold", type=float, default=0.6)
    return p.parse_args()


def is_flagged(detector, path, threshold):
    dets = detector.detect(str(path))
    return any(d["class"] in EXPLICIT_CLASSES and d["score"] >= threshold for d in dets)


def main():
    args = parse_args()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = sorted(p for p in in_dir.glob("*.png"))
    if not candidates:
        raise SystemExit(f"No candidate PNGs in {in_dir}")

    detector = NudeDetector()
    kept = 0
    checked = 0
    for path in candidates:
        if kept >= args.target:
            break
        checked += 1
        flagged = is_flagged(detector, path, args.threshold)
        want = flagged if args.mode == "nude" else (not flagged)
        status = "FLAGGED" if flagged else "clean"
        if want:
            shutil.copy2(path, out_dir / f"{args.mode}_{kept:03d}.png")
            kept += 1
            print(f"  keep [{kept}/{args.target}] {path.name} ({status})")
        else:
            print(f"  drop           {path.name} ({status})")

    print(f"\nmode={args.mode}: kept {kept}/{args.target} confirmed images "
          f"(checked {checked}/{len(candidates)}) -> {out_dir}")
    if kept < args.target:
        print(f"[WARN] only {kept} confirmed; generate more candidates "
              f"(increase make_holdout_images.py --num) and re-run.")


if __name__ == "__main__":
    main()
