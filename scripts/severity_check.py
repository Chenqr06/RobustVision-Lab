"""七种扰动在五档上的客观强度：SSIM 和 L2。用来验证"第 3 档"在各扰动间是否可比。"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import DATA_DIR, OUT_DIR
from dataio.cifar import denormalize, get_loaders, load_npz
from experiments import analysis
from experiments.grid import FIXED_SEED, SINGLE, STRENGTHS, _perturb
from metrics.image import ssim

RES_DIR = OUT_DIR / "results" / "summary"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=512)
    args = ap.parse_args()

    _, _, test_x, _ = load_npz(str(DATA_DIR))
    x = torch.from_numpy(test_x[:args.n]).permute(0, 3, 1, 2).float().div(255).cuda()

    rows = []
    for name in SINGLE:
        for s in STRENGTHS:
            y = _perturb(name, x, s)
            ssim_v = ssim(x, y).mean().item()
            l2 = (x - y).pow(2).mean().sqrt().item()
            rows.append({"perturbation": name, "strength": s, "ssim": ssim_v, "rmse": l2})
            print(f"{name:15s} s={s}  SSIM {ssim_v:.3f}  RMSE {l2:.3f}")

    RES_DIR.mkdir(parents=True, exist_ok=True)
    analysis.write_csv(RES_DIR / "severity_check.csv", rows,
                       ["perturbation", "strength", "ssim", "rmse"])

    print("\n各档的 SSIM 范围（越小说明这一档越狠）：")
    for s in STRENGTHS:
        vals = [r["ssim"] for r in rows if r["strength"] == s]
        print(f"  s={s}: {min(vals):.3f} ~ {max(vals):.3f}  (跨度 {max(vals) - min(vals):.3f})")


if __name__ == "__main__":
    main()
