"""CIFAR-100 的多种子汇总。主表那边把 cifar100 排除了，这里单独算。

重点是复合扰动的交互项：在 CIFAR-10 上 bright_contrast 是负的，
在 CIFAR-100 单种子下是正的。三个种子能不能把这条坐实。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "outputs" / "results"
OUT = RES / "summary"


def load(dataset: str, model: str, seeds, name: str) -> pd.DataFrame:
    frames = []
    for s in seeds:
        p = RES / f"{dataset}_{model}_seed{s}" / name
        if p.exists():
            frames.append(pd.read_csv(p).assign(seed=s))
    return pd.concat(frames) if frames else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar100")
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--seeds", default="42,43,44")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s]
    OUT.mkdir(parents=True, exist_ok=True)

    clean = load(args.dataset, args.model, seeds, "e0_clean.csv")
    if clean.empty:
        raise SystemExit(f"没有 {args.dataset} {args.model} 的结果")

    per_seed = clean[["seed", "accuracy", "ece15", "aurc"]].sort_values("seed")
    print(f"== {args.dataset} / {args.model} / {len(per_seed)} 个种子 ==")
    print(per_seed.round(4).to_string(index=False))
    print(f"accuracy {clean.accuracy.mean():.4f} ± {clean.accuracy.std():.4f}"
          f" | ECE {clean.ece15.mean():.4f} ± {clean.ece15.std():.4f}")

    clean.groupby("seed").mean(numeric_only=True).to_csv(
        OUT / f"{args.dataset}_{args.model}_clean_by_seed.csv")

    e1 = load(args.dataset, args.model, seeds, "e1_single.csv")
    agg = (e1.groupby(["perturbation", "strength"])
           .agg(acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
                ece_mean=("ece15", "mean"), runs=("accuracy", "size"))
           .reset_index())
    agg["acc_std"] = agg.acc_std.fillna(0.0)
    base = clean.accuracy.mean()
    agg["acc_rel"] = agg.acc_mean / base
    agg.to_csv(OUT / f"{args.dataset}_{args.model}_e1_mean_std.csv", index=False)

    print("\n== 满强度准确率 ==")
    tail = agg[agg.strength == 1.0].set_index("perturbation")
    print(tail[["acc_mean", "acc_std", "acc_rel"]].round(3).to_string())

    e2 = load(args.dataset, args.model, seeds, "e2_composite.csv")
    print("\n== 复合扰动交互项（每个复合跨种子） ==")
    tab = (e2.groupby("composite").interaction
           .agg(mean="mean", std="std", min="min", max="max", seeds="size"))
    tab["all_positive"] = e2.groupby("composite").interaction.apply(lambda v: bool((v > 0).all()))
    tab["all_negative"] = e2.groupby("composite").interaction.apply(lambda v: bool((v < 0).all()))
    print(tab.round(3).to_string())

    fam = e2.groupby(["seed", "family"]).interaction.mean().unstack()
    print("\n== 按 family，逐种子 ==")
    print(fam.round(3).to_string())
    print("family 均值：", e2.groupby("family").interaction.mean().round(3).to_dict())

    e2.groupby("composite").interaction.agg(["mean", "std"]).to_csv(
        OUT / f"{args.dataset}_{args.model}_e2_interaction.csv")

    print("\n== 与单个种子的比较 ==")
    one = e2[e2.seed == seeds[0]]
    one_gap = one[one.composite == "bright_contrast"].interaction.mean()
    all_gap = tab.loc["bright_contrast", "mean"]
    print(f"bright_contrast: 单种子 {one_gap:+.3f} -> {len(seeds)} 种子 {all_gap:+.3f}"
          f" (std {tab.loc['bright_contrast', 'std']:.3f})")
    print(f"输出在 {OUT}")


if __name__ == "__main__":
    main()
