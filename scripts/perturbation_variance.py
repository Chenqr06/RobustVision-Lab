"""把扰动本身的随机性测出来：同一条件换 5 个扰动种子，看准确率抖多少。
训练种子的方差之外，这是第二份不确定性来源。"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import CKPT_DIR, DATA_DIR, OUT_DIR
from dataio.cifar import get_loaders
from experiments import analysis
from experiments.grid import SINGLE, STRENGTHS, run_one
from metrics import accuracy, ece
from models import load_checkpoint

RES_DIR = OUT_DIR / "results"
PERTURB_SEEDS = [0, 1, 2, 3, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--strength", type=float, default=1.0)
    args = ap.parse_args()

    import pandas as pd

    run = f"{args.model}_seed{args.seed}"
    df = pd.read_csv(RES_DIR / run / "e1_single.csv")
    # 只看有随机性的那几种；模糊、亮度、对比度是确定性的，换种子当然一样
    stochastic = {"gaussian_noise", "motion_blur", "occlusion"}
    sub = df[(df.strength == args.strength) & df.perturbation.isin(stochastic)]
    pick = sub.nsmallest(3, "accuracy").perturbation.tolist()
    print(f"{run} 最差的三个条件：{pick}")

    _, _, test_loader = get_loaders(root=DATA_DIR, num_workers=0)
    model = load_checkpoint(CKPT_DIR / f"{run}.pt", args.model)

    rows = []
    for name in pick:
        for ps in PERTURB_SEEDS:
            probs, labels = run_one(model, test_loader, name, args.strength, seed=ps)
            rows.append({
                "model": args.model,
                "training_seed": args.seed,
                "perturbation": name,
                "strength": args.strength,
                "perturb_seed": ps,
                "accuracy": accuracy(probs, labels),
                "ece15": ece(probs, labels, 15),
            })
            print(f"  {name:14s} seed {ps}  acc {rows[-1]['accuracy']:.4f}")

    analysis.write_csv(RES_DIR / run / "e11_perturb_seeds.csv", rows,
                       ["model", "training_seed", "perturbation", "strength",
                        "perturb_seed", "accuracy", "ece15"])

    print("\n同一条件、不同扰动种子：")
    for name in pick:
        acc = [r["accuracy"] for r in rows if r["perturbation"] == name]
        print(f"  {name:14s} {np.mean(acc):.4f} ± {np.std(acc, ddof=1):.4f} "
              f"(min {min(acc):.4f}, max {max(acc):.4f})")


if __name__ == "__main__":
    main()
