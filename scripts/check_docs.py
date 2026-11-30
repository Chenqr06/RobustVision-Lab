"""把 README 里手写的数字和结果 CSV 对一遍，防止文档和数据脱节。"""

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SUM = ROOT / "outputs" / "results" / "summary"
R18 = ROOT / "outputs" / "results" / "resnet18_seed42"
C100 = ROOT / "outputs" / "results" / "cifar100_resnet18_seed42"

READMES = ["README.md", "README.zh-CN.md"]
readme = "".join((ROOT / n).read_text(encoding="utf-8") for n in READMES)
bad = []

clean = pd.read_csv(SUM / "clean_summary.csv").set_index("model")
for m, name in (("resnet18", "ResNet18"), ("resnet50", "ResNet50")):
    want = f"{clean.loc[m, 'acc_mean']:.4f} ± {clean.loc[m, 'acc_std']:.4f}"
    if want not in readme:
        bad.append(f"基线 {name}: 期望 {want}")

e1 = pd.read_csv(SUM / "e1_mean_std.csv")
tail = e1[(e1.model == "resnet18") & (e1.strength == 1.0)].set_index("perturbation")
for pert in ("gaussian_noise", "gaussian_blur", "motion_blur", "contrast", "occlusion", "brightness", "jpeg"):
    want = f"{tail.loc[pert, 'acc_mean']:.3f}"
    if want not in readme:
        bad.append(f"s=1.0 {pert}: 期望 {want}")

# CIFAR-100 表：four columns per row
c1 = pd.read_csv(C100 / "e1_single.csv")
c1 = c1[c1.strength == 1.0].set_index("perturbation")
c_clean = pd.read_csv(C100 / "e0_clean.csv")["accuracy"][0]
acc = f"{c_clean:.3f}"
if acc != "0.776":
    bad.append(f"C100 clean: 文档写 0.776，实际 {acc}")
for pert in ("gaussian_noise", "gaussian_blur", "jpeg", "motion_blur",
             "contrast", "occlusion", "brightness"):
    want = f"{c1.loc[pert, 'accuracy']:.3f}"
    if want not in readme:
        bad.append(f"C100 {pert}: 期望 {want}")

# 复合 family
for d, label, want in ((R18, "C10", "-0.060"), (C100, "C100", "0.041")):
    e2 = pd.read_csv(d / "e2_composite.csv")
    got = f"{e2[e2.composite == 'bright_contrast'].interaction.mean():.3f}"
    if got != want.lstrip("-") and got != want:
        bad.append(f"{label} bright_contrast: 文档 {want}，实际 {got}")

print("不一致：", bad if bad else "无")
