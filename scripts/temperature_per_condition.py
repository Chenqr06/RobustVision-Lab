"""逐条件温度缩放。T 在"加了同样腐蚀的验证集"上拟合，不碰测试集。"""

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
from experiments.grid import run_one
from metrics import apply_temperature, ece, error_detection_auroc, fit_temperature
from models import load_checkpoint
from perturbations.composite import COMPOSITES

RES_DIR = OUT_DIR / "results"
PROB_DIR = OUT_DIR / "probs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--strength", type=float, default=1.0)
    args = ap.parse_args()

    run = f"{args.model}_seed{args.seed}"
    _, val_loader, _ = get_loaders(root=DATA_DIR, num_workers=0)
    model = load_checkpoint(CKPT_DIR / f"{run}.pt", args.model)

    conds = [("clean", None)] + [(n, n) for n in COMPOSITES] + [(n, n) for n in
                                                               ("gaussian_noise", "gaussian_blur",
                                                                "motion_blur", "jpeg", "occlusion")]
    val = {}
    for name, pert in conds:
        s = 0.0 if pert is None else args.strength
        val[name] = run_one(model, val_loader, pert, s, seed=42)

    t_global = fit_temperature(*val["clean"])

    rows = []
    for name, _ in conds:
        test = np.load(PROB_DIR / run / f"{name}_s{args.strength if name != 'clean' else 0.0:.1f}.npz")
        probs = torch.from_numpy(test["probs"])
        labels = torch.from_numpy(test["labels"])
        t_cond = fit_temperature(*val[name])
        raw = ece(probs, labels, 15)
        rows.append({
            "model": args.model,
            "condition": name if name == "clean" else f"{name}_s{args.strength:.1f}",
            "t_global": t_global,
            "ece_global": ece(apply_temperature(probs, t_global), labels, 15),
            "t_cond": t_cond,
            "ece_cond": ece(apply_temperature(probs, t_cond), labels, 15),
            "ece_raw": raw,
            "auroc_raw": error_detection_auroc(probs, labels),
            "auroc_cond": error_detection_auroc(apply_temperature(probs, t_cond), labels),
        })
        print(f"{rows[-1]['condition']:22s} raw {raw:.3f} | 全局 T={t_global:.2f} -> "
              f"{rows[-1]['ece_global']:.3f} | 该条件 T={t_cond:.2f} -> {rows[-1]['ece_cond']:.3f}")

    analysis.write_csv(RES_DIR / run / "e7b_temperature_cond.csv", rows,
                       ["model", "condition", "t_global", "ece_global", "t_cond",
                        "ece_cond", "ece_raw", "auroc_raw", "auroc_cond"])

    shifted = [r for r in rows if r["condition"] != "clean"]
    print(f"\n偏移条件下平均 ECE：原始 "
          f"{np.mean([r['ece_raw'] for r in shifted]):.3f} → 全局 T "
          f"{np.mean([r['ece_global'] for r in shifted]):.3f} → 逐条件 T "
          f"{np.mean([r['ece_cond'] for r in shifted]):.3f}")

    # 温度是保序变换，AUROC 一动不动的；ECE 掉得多说明只是把概率压平了
    print(f"错误检测 AUROC：原始 {np.mean([r['auroc_raw'] for r in shifted]):.3f}"
          f" -> 逐条件 T {np.mean([r['auroc_cond'] for r in shifted]):.3f}")
    big = [r for r in shifted if r["t_cond"] > 20]
    if big:
        print(f"警告：{len(big)} 个条件的 T 超过 20，接近退化解，ECE 低不代表有信息")


if __name__ == "__main__":
    main()
