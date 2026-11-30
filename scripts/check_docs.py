"""把 README 里手写的数字和结果 CSV 对一遍，防止文档和数据脱节。"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SUM = ROOT / "outputs" / "results" / "summary"

READMES = ["README.md", "README.zh-CN.md"]
readme = "".join((ROOT / n).read_text(encoding="utf-8") for n in READMES)
bad = []

clean = pd.read_csv(SUM / "clean_summary.csv").set_index("model")
for m, name in (("resnet18", "ResNet18"), ("resnet50", "ResNet50")):
    want = f"{clean.loc[m, 'acc_mean']:.4f} ± {clean.loc[m, 'acc_std']:.4f}"
    if want not in readme:
        bad.append(f"CIFAR-10 基线 {name}: 期望 {want}")

e1 = pd.read_csv(SUM / "e1_mean_std.csv")
tail = e1[(e1.model == "resnet18") & (e1.strength == 1.0)].set_index("perturbation")
for pert in ("gaussian_noise", "gaussian_blur", "motion_blur", "contrast",
             "occlusion", "brightness", "jpeg"):
    want = f"{tail.loc[pert, 'acc_mean']:.3f}"
    if want not in readme:
        bad.append(f"CIFAR-10 s=1.0 {pert}: 期望 {want}")

c1 = pd.read_csv(SUM / "cifar100_resnet18_e1_mean_std.csv")
c1 = c1[c1.strength == 1.0].set_index("perturbation")
c100_clean = pd.read_csv(SUM / "cifar100_resnet18_clean_by_seed.csv")
want = f"{c100_clean.accuracy.mean():.4f} ± {c100_clean.accuracy.std():.4f}"
if want not in readme:
    bad.append(f"CIFAR-100 基线: 期望 {want}")
for pert in ("gaussian_noise", "gaussian_blur", "jpeg", "motion_blur",
             "contrast", "occlusion", "brightness"):
    got = f"{c1.loc[pert, 'acc_mean']:.3f}"
    if got not in readme:
        bad.append(f"CIFAR-100 s=1.0 {pert}: 期望 {got}")

# 逐强度交互项：bright_contrast 两边每一档都得出现在文档里
inter = pd.read_csv(SUM / "resnet18_interaction_by_strength.csv")
for ds in ("cifar10", "cifar100"):
    sub = inter[(inter.dataset == ds) & (inter.composite == "bright_contrast")]
    for _, r in sub.iterrows():
        got = f"{abs(r['mean']):.3f}"
        if got not in readme:
            bad.append(f"{ds} bright_contrast s={r['strength']}: 期望 {got}")

print("不一致：", bad if bad else "无")
