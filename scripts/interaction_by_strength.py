"""交互项按强度拆开看。

把八个复合在每个强度上的 gap 列出来，跨种子给均值和 std。
理由：交互项对强度极其敏感，用跨强度的均值汇报会把一个极端档位放大成"结论"。
bright_contrast 就是例子——均值从 -0.060 变成 +0.041 看着像跨数据集反转，
其实是 s=0.8 那一档在两边的深度不同。
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "outputs" / "results"
OUT = RES / "summary"

ORDER = ["noise_jpeg", "noise_blur", "noise_noise", "noise_occ",
         "blur_motion", "blur_bright", "bright_contrast", "triple"]


def run_dir(dataset, model, seed):
    # cifar10 的结果目录没有数据集前缀（历史原因），cifar100 有
    stem = f"{model}_seed{seed}" if dataset == "cifar10" else f"{dataset}_{model}_seed{seed}"
    return RES / stem


def collect(dataset, model, seeds):
    frames = []
    for s in seeds:
        p = run_dir(dataset, model, s) / "e2_composite.csv"
        if p.exists():
            frames.append(pd.read_csv(p).assign(seed=s))
    if not frames:
        return None
    return pd.concat(frames)


def table(df):
    if df is None:
        return None
    g = df.groupby(["composite", "strength"]).interaction.agg(["mean", "std", "size"])
    g = g.reset_index()
    g.columns = ["composite", "strength", "mean", "std", "n"]
    g["std"] = g["std"].fillna(0.0)
    return g.sort_values(["composite", "strength"])


def show(g, tag):
    print(f"== {tag} ==")
    piv = g.pivot(index="composite", columns="strength", values="mean").reindex(ORDER)
    print(piv.round(3).to_string())
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--seeds", default="42,43,44")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s]

    OUT.mkdir(parents=True, exist_ok=True)
    out = []
    for ds in ("cifar10", "cifar100"):
        g = table(collect(ds, args.model, seeds))
        if g is None:
            print(f"{ds}: 没有结果，跳过")
            continue
        g.insert(0, "dataset", ds)
        out.append(g)
        show(g, f"{ds} / {args.model} / {len(seeds)} seeds")

    if not out:
        raise SystemExit("没有任何结果")

    both = pd.concat(out)
    both.to_csv(OUT / f"{args.model}_interaction_by_strength.csv", index=False)

    # 并排看同一复合的强度曲线
    wide = both.pivot_table(index=["composite", "strength"], columns="dataset",
                            values="mean").reindex(
        pd.MultiIndex.from_product([ORDER, sorted(both.strength.unique())]))
    print("== 并排（cifar10 | cifar100）==")
    print(wide.round(3).to_string())
    print(f"\n输出在 {OUT / f'{args.model}_interaction_by_strength.csv'}")


if __name__ == "__main__":
    main()
