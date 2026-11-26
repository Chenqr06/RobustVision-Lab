"""把三个种子的概率平均成 deep ensemble，复用同一套指标。"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import OUT_DIR, save_json, stamp
from experiments import analysis, figures
from metrics import accuracy, ece, error_detection_auroc, risk_coverage

PROB_DIR = OUT_DIR / "probs"
ENS_DIR = OUT_DIR / "ensemble"
FIG_DIR = OUT_DIR / "figures"


def load_grid(model: str, seeds: list[int]):
    dirs = [PROB_DIR / f"{model}_seed{s}" for s in seeds]
    missing = [d for d in dirs if not d.exists()]
    if missing:
        raise SystemExit(f"缺缓存：{missing}")
    tags = sorted(p.stem for p in dirs[0].glob("*.npz"))
    grid = {}
    for tag in tags:
        probs, labels = [], None
        for d in dirs:
            arr = np.load(d / f"{tag}.npz")
            probs.append(arr["probs"])
            labels = arr["labels"]
        name, s = tag.rsplit("_s", 1)
        grid[(name, float(s))] = (torch.from_numpy(np.mean(probs, 0)), torch.from_numpy(labels))
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--seeds", default="42,43,44")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    grid = load_grid(args.model, seeds)
    out = ENS_DIR / args.model
    (out / "probs").mkdir(parents=True, exist_ok=True)

    for (name, s), (probs, labels) in grid.items():
        np.savez(out / "probs" / f"{name}_s{s:.1f}.npz", probs=probs.numpy(), labels=labels.numpy())

    clean_probs, clean_labels = grid[("clean", 0.0)]
    rc = risk_coverage(clean_probs, clean_labels)
    clean = {
        "model": f"{args.model}_ens",
        "accuracy": accuracy(clean_probs, clean_labels),
        "ece15": ece(clean_probs, clean_labels, 15),
        "ece_adaptive": ece(clean_probs, clean_labels, 15, adaptive=True),
        "auroc_err": error_detection_auroc(clean_probs, clean_labels),
        "aurc": rc["aurc"],
        "risk_at_0.8": rc["risk_at_0.8"],
        "risk_at_0.9": rc["risk_at_0.9"],
    }
    analysis.write_csv(out / "e0_clean.csv", [clean], list(clean))

    e1 = analysis.e1_table(grid, f"{args.model}_ens")
    analysis.write_csv(out / "e1_single.csv", e1, analysis.E1_FIELDS)

    e2 = analysis.e2_table(grid, f"{args.model}_ens")
    analysis.write_csv(out / "e2_composite.csv", e2, analysis.E2_FIELDS)

    e6 = analysis.e6_table(grid, f"{args.model}_ens")
    analysis.write_csv(out / "e6_selective.csv", e6, analysis.E6_FIELDS)

    figures.robustness_curve(grid, f"{args.model}_ens", FIG_DIR / f"{args.model}_ens_robustness.png")
    figures.risk_coverage_plot(grid, f"{args.model}_ens", FIG_DIR / f"{args.model}_ens_risk_coverage.png")

    save_json({
        "run_id": f"ensemble_{args.model}",
        "experiment": "ensemble",
        "model": f"{args.model}_ens",
        "members": [f"{args.model}_seed{s}" for s in seeds],
        "metrics": clean,
        "timestamp": stamp(),
    }, out / "record.json")

    print(f"{args.model} ensemble：clean acc {clean['accuracy']:.4f} | ECE {clean['ece15']:.4f} "
          f"| AUROC {clean['auroc_err']:.3f} | AURC {clean['aurc']:.4f}")
    worst = min(((k, v) for k, v in grid.items() if k[0] not in ("clean",)),
                key=lambda kv: accuracy(*kv[1]))
    print(f"最差条件 {worst[0][0]} s={worst[0][1]:.1f}：{accuracy(*worst[1]):.4f}")


if __name__ == "__main__":
    main()
