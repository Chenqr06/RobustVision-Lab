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


@torch.no_grad()
def adapt_and_predict(model, loader, pert, strength):
    net = model.net
    reset_bn(net)
    net.train()
    for x, _ in loader:
        x = x.to(model.device, non_blocking=True)
        if pert is not None:
            x = normalize(_perturb(pert, denormalize(x), strength))
        net(x)
    net.eval()

    ps, ys = [], []
    for x, y in loader:
        x = x.to(model.device, non_blocking=True)
        if pert is not None:
            x = normalize(_perturb(pert, denormalize(x), strength))
        ps.append(model.predict_proba(x).float().cpu())
        ys.append(y)
    return torch.cat(ps), torch.cat(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--seed", type=int, default=42)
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
            probs, _ = adapt_and_predict(model, test_loader, name, s)
            rows.append({
                "model": args.model,
                "perturbation": name,
                "strength": s,
                "acc_base": accuracy(base_probs, labels),
                "acc_bn": accuracy(probs, labels),
                "ece_base": ece(base_probs, labels, 15),
                "ece_bn": ece(probs, labels, 15),
            })
            print(f"{name:16s} s={s}  acc {rows[-1]['acc_base']:.3f} -> {rows[-1]['acc_bn']:.3f}"
                  f" | ECE {rows[-1]['ece_base']:.3f} -> {rows[-1]['ece_bn']:.3f}")

    analysis.write_csv(RES_DIR / run / "e12_bn_adapt.csv", rows,
                       ["model", "perturbation", "strength", "acc_base", "acc_bn",
                        "ece_base", "ece_bn"])
    print(f"\n平均：acc {np.mean([r['acc_base'] for r in rows]):.4f} -> "
          f"{np.mean([r['acc_bn'] for r in rows]):.4f} | "
          f"ECE {np.mean([r['ece_base'] for r in rows]):.3f} -> "
          f"{np.mean([r['ece_bn'] for r in rows]):.3f}")


if __name__ == "__main__":
    main()
