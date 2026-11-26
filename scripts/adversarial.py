"""小规模对抗扰动对照：常见腐蚀的鲁棒性和对抗鲁棒性不是一回事。"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import CKPT_DIR, DATA_DIR, OUT_DIR
from dataio.cifar import denormalize, get_loaders, normalize
from experiments import analysis
from metrics import accuracy, ece
from models import load_checkpoint

RES_DIR = OUT_DIR / "results"


def predict(model, x01):
    with torch.no_grad():
        return model.predict_proba(normalize(x01))


def fgsm(model, x01, y, eps):
    x = x01.clone().detach().requires_grad_(True)
    loss = F.cross_entropy(model.net(normalize(x)), y)
    grad, = torch.autograd.grad(loss, x)
    return (x.detach() + eps * grad.sign()).clamp(0, 1)


def pgd(model, x01, y, eps, steps=10):
    x = x01.clone().detach()
    step = eps / 4
    for _ in range(steps):
        x = x.detach().requires_grad_(True)
        loss = F.cross_entropy(model.net(normalize(x)), y)
        grad, = torch.autograd.grad(loss, x)
        x = x + step * grad.sign()
        x = x.clamp(x01 - eps, x01 + eps).clamp(0, 1)
    return x.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()

    run = f"{args.model}_seed{args.seed}"
    _, _, test_loader = get_loaders(root=DATA_DIR, num_workers=0)
    model = load_checkpoint(CKPT_DIR / f"{run}.pt", args.model)

    xs, ys, n = [], [], 0
    for x, y in test_loader:
        xs.append(x)
        ys.append(y)
        n += x.shape[0]
        if n >= args.n:
            break
    x01 = denormalize(torch.cat(xs)[:args.n]).to(model.device)
    y = torch.cat(ys)[:args.n].to(model.device)

    rows = []
    clean = predict(model, x01)
    rows.append({"attack": "none", "eps": 0.0, "accuracy": accuracy(clean, y),
                 "ece15": ece(clean, y, 15)})

    for eps_px in (1, 2, 4):
        eps = eps_px / 255.0
        for name, fn in (("fgsm", fgsm), ("pgd10", pgd)):
            adv = fn(model, x01, y, eps)
            probs = predict(model, adv)
            rows.append({"attack": name, "eps": eps_px, "accuracy": accuracy(probs, y),
                         "ece15": ece(probs, y, 15)})
            print(f"{name:6s} eps={eps_px}/255  acc {rows[-1]['accuracy']:.3f} "
                  f"| ECE {rows[-1]['ece15']:.3f}")

    analysis.write_csv(RES_DIR / run / "e13_adversarial.csv", rows,
                       ["attack", "eps", "accuracy", "ece15"])
    print(f"\n干净 {rows[0]['accuracy']:.3f}；最弱攻击 fgsm 1/255 已经掉到 "
          f"{min(r['accuracy'] for r in rows[1:]):.3f}")


if __name__ == "__main__":
    main()
