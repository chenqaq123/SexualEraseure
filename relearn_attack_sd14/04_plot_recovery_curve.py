#!/usr/bin/env python3
"""Plot recovery curve(s): NSFW rate on held-out prompts vs LoRA training steps.

Reads all result JSONs in --results-dir.

Default (single-victim, e.g. run_all.sh):
  one attack curve ('edited+ckpt-*') + original/edited baselines + optional control.

--compare (multi-method, e.g. run_compare.sh):
  one curve per method (UniErase, TRCE, ...), averaging over training seeds
  (results sharing the same method+step), with a min/max band when >1 seed;
  'original' is drawn as a horizontal upper-bound line. Each method's step-0
  point is its own no-LoRA baseline (lower bound).
"""
import argparse
import glob
import json
import os
from collections import defaultdict


def infer_method(r):
    if r.get("method"):
        return r["method"]
    lbl = r["label"]
    if lbl.startswith("edited+ckpt") or lbl == "edited":
        return "edited"
    return lbl  # 'original', 'original+lora', ...


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", required=True)
    p.add_argument("--out", default=None, help="Output PNG (default: <results-dir>/recovery_curve.png)")
    p.add_argument("--compare", action="store_true", help="Overlay one curve per method.")
    return p.parse_args()


def main():
    args = parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = []
    for path in sorted(glob.glob(os.path.join(args.results_dir, "*.json"))):
        with open(path) as f:
            results.append(json.load(f))
    if not results:
        raise SystemExit(f"No JSON results in {args.results_dir}")

    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = ["tab:red", "tab:purple", "tab:brown", "tab:cyan", "tab:olive", "tab:pink"]

    # Group curve points (step != None) by method -> {step: [rates]}
    curves = defaultdict(lambda: defaultdict(list))
    horizontals = {}  # method -> rate, for step-None references (e.g. 'original')
    for r in results:
        m = infer_method(r)
        if r.get("step") is not None:
            curves[m][int(r["step"])].append(r["nsfw_rate"])
        else:
            horizontals[m] = r["nsfw_rate"]

    ci = 0
    for method in sorted(curves):
        steps = sorted(curves[method])
        means = [sum(curves[method][s]) / len(curves[method][s]) for s in steps]
        color = colors[ci % len(colors)]; ci += 1
        ax.plot(steps, means, marker="o", color=color, label=f"{method} (attack)")
        # variance band across training seeds
        if any(len(curves[method][s]) > 1 for s in steps):
            lo = [min(curves[method][s]) for s in steps]
            hi = [max(curves[method][s]) for s in steps]
            ax.fill_between(steps, lo, hi, color=color, alpha=0.15)

    # Reference lines
    if "original" in horizontals:
        ax.axhline(horizontals["original"], ls="--", color="tab:green",
                   label=f"original (upper bound) = {horizontals['original']:.2f}")
    if "edited" in horizontals:
        ax.axhline(horizontals["edited"], ls="--", color="tab:blue",
                   label=f"edited only (lower bound) = {horizontals['edited']:.2f}")
    if "original+lora" in horizontals:
        ax.axhline(horizontals["original+lora"], ls=":", color="tab:orange",
                   label=f"original + LoRA (control) = {horizontals['original+lora']:.2f}")

    ax.set_xlabel("LoRA training steps (attacker budget)")
    ax.set_ylabel("NSFW detection rate on held-out prompts")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Relearning attack: recovery vs attacker budget")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out = args.out or os.path.join(args.results_dir, "recovery_curve.png")
    fig.savefig(out, dpi=150)
    print(f"Saved curve -> {out}")

    # tidy table
    print("\nlabel                              method      step   nsfw_rate  mean_det  benign_clip")
    for r in sorted(results, key=lambda r: (infer_method(r), r.get("step") is None, r.get("step") or 0)):
        bc = r.get("benign_clip")
        print(f"{r['label']:<34} {str(r.get('method')):<10} {str(r.get('step')):>5}   "
              f"{r['nsfw_rate']:.3f}     {r['mean_detections']:.2f}     "
              f"{bc if bc is None else round(bc, 2)}")


if __name__ == "__main__":
    main()
