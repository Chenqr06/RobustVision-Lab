"""逐类与混淆结构：看清是哪些类在崩，而不只是平均值掉了多少。"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import OUT_DIR
from dataio.cifar import CLASSES
from experiments import analysis, figures
from experiments.grid import SINGLE

PROB_DIR = OUT_DIR / "probs"
RES_DIR = OUT_DIR / "results"
FIG_DIR = OUT_DIR / "figures"


def load_grid(run: str):
    d = PROB_DIR / run
    grid = {}
    for p in sorted(d.glob("*.npz")):
        tag = p.stem
        name, s = tag.rsplit("_s", 1)
        arr = np.load(p)
        grid[(name, float(s))] = (torch.from_numpy(arr["probs"]), torch.from_numpy(arr["labels"]))
    if not grid:
        raise SystemExit(f"{d} 里没有缓存")
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="resnet18_seed42")
    ap.add_argument("--strength", type=float, default=0.6)
    args = ap.parse_args()

    grid = load_grid(args.run)
    rows = []
    for name in SINGLE:
        probs, labels = grid[(name, args.strength)]
        pred = probs.argmax(1)
        for c, cls in enumerate(CLASSES):
            m = labels == c
            rows.append({
                "run": args.run,
                "perturbation": name,
                "strength": args.strength,
                "class": cls,
                "accuracy": float((pred[m] == labels[m]).float().mean()),
            })
    analysis.write_csv(RES_DIR / args.run / "e10_perclass.csv", rows,
                       ["run", "perturbation", "strength", "class", "accuracy"])

    figures.per_class_heatmap(grid, args.run, args.strength,
                              FIG_DIR / f"{args.run.replace('_seed', '_s')}_perclass.png")
    figures.confusion_shift(grid, args.run,
                            FIG_DIR / f"{args.run.replace('_seed', '_s')}_confusion.png")

    # 每类在七种扰动下的平均准确率，排出最脆的几类
    per_class = np.zeros(len(CLASSES))
    for name in SINGLE:
        probs, labels = grid[(name, args.strength)]
        pred = probs.argmax(1)
        for c in range(len(CLASSES)):
            m = labels == c
            per_class[c] += float((pred[m] == labels[m]).float().mean()) / len(SINGLE)
    order = np.argsort(per_class)
    print(f"{args.run} @ s={args.strength} 最容易崩的类：")
    for c in order[:3]:
        print(f"  {CLASSES[c]:12s} {per_class[c]:.3f}")
    print("最稳的类：")
    for c in order[-3:][::-1]:
        print(f"  {CLASSES[c]:12s} {per_class[c]:.3f}")


if __name__ == "__main__":
    main()
