"""BN-adapt：用测试批次的统计量替换 BN 的 running stats。
腐蚀基准上的标准 baseline，代价是每个 batch 多一次前向，不需要梯度。"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import CKPT_DIR, DATA_DIR, OUT_DIR
from dataio.cifar import denormalize, get_loaders, normalize
from experiments import analysis
from experiments.grid import FIXED_SEED, _perturb
from metrics import accuracy, ece
from models import load_checkpoint
from perturbations.composite import COMPOSITES

RES_DIR = OUT_DIR / "results"
PROB_DIR = OUT_DIR / "probs"


def reset_bn(net):
    for m in net.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.reset_running_stats()
            m.momentum = None          # 用累积平均，一个 pass 就把统计量定下来


def prep(x, pert, strength, device):
    x = x.to(device, non_blocking=True)
    if pert is not None:
        x = normalize(_perturb(pert, denormalize(x), strength))
    return x


@torch.no_grad()
def adapt_full(model, loader, pert, strength):
    """整个测试集累积统计量再评估。transductive，部署时做不到，只作上界参考。"""
    net = model.net
    reset_bn(net)
    net.train()
    for x, _ in loader:
        net(prep(x, pert, strength, model.device))
    net.eval()

    ps, ys = [], []
    for x, y in loader:
        ps.append(model.predict_proba(prep(x, pert, strength, model.device)).float().cpu())
        ys.append(y)
    return torch.cat(ps), torch.cat(ys)


@torch.no_grad()
def adapt_batch(model, loader, pert, strength):
    """每个 batch 自己估统计量，不看别的样本。这才是能部署的 BN-adapt。"""
    net = model.net
    ps, ys = [], []
    for x, y in loader:
        x = prep(x, pert, strength, model.device)
        reset_bn(net)
        net.train()
        net(x)
        net.eval()
        ps.append(model.predict_proba(x).float().cpu())
        ys.append(y)
    return torch.cat(ps), torch.cat(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", default="both", choices=("full", "batch", "both"))
    args = ap.parse_args()

    run = f"{args.model}_seed{args.seed}"
    _, _, test_loader = get_loaders(root=DATA_DIR, num_workers=0)
    model = load_checkpoint(CKPT_DIR / f"{run}.pt", args.model)

    rows = []
    for s in (0.6, 1.0):
        for name in list(COMPOSITES) + ["gaussian_noise", "gaussian_blur", "jpeg"]:
            base = np.load(PROB_DIR / run / f"{name}_s{s:.1f}.npz")
            base_probs = torch.from_numpy(base["probs"])
            labels = torch.from_numpy(base["labels"])
            row = {"model": args.model, "perturbation": name, "strength": s,
                   "acc_base": accuracy(base_probs, labels),
                   "ece_base": ece(base_probs, labels, 15)}
            for mode, fn in (("full", adapt_full), ("batch", adapt_batch)):
                if args.mode in (mode, "both"):
                    probs, _ = fn(model, test_loader, name, s)
                    row[f"acc_{mode}"] = accuracy(probs, labels)
                    row[f"ece_{mode}"] = ece(probs, labels, 15)
            rows.append(row)
            msg = f"{name:16s} s={s}  base {row['acc_base']:.3f}"
            for k in ("batch", "full"):
                if f"acc_{k}" in row:
                    msg += f" | {k} {row[f'acc_{k}']:.3f}"
            print(msg)

    cols = ["model", "perturbation", "strength", "acc_base", "ece_base"]
    for k in ("batch", "full"):
        if f"acc_{k}" in rows[0]:
            cols += [f"acc_{k}", f"ece_{k}"]
    analysis.write_csv(RES_DIR / run / "e12_bn_adapt.csv", rows, cols)

    msg = f"\n平均：base acc {np.mean([r['acc_base'] for r in rows]):.4f}"
    for k in ("batch", "full"):
        if f"acc_{k}" in rows[0]:
            msg += (f" -> {k} {np.mean([r[f'acc_{k}'] for r in rows]):.4f}"
                    f" (ECE {np.mean([r['ece_base'] for r in rows]):.3f}"
                    f" -> {np.mean([r[f'ece_{k}'] for r in rows]):.3f})")
    print(msg)


if __name__ == "__main__":
    main()
