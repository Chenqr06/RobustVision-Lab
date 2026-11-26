"""下载 CIFAR-10/100 并转成本地 npz。官方源在国内基本下不动，走 hf-mirror。"""

import argparse
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

SPECS = {
    "cifar10": {
        "npz": "cifar10.npz", "raw": "raw", "label_col": "label",
        "base": "https://hf-mirror.com/datasets/uoft-cs/cifar10/resolve/main/plain_text",
        "shapes": ((50000, 32, 32, 3), (10000, 32, 32, 3)),
    },
    "cifar100": {
        "npz": "cifar100.npz", "raw": "raw100", "label_col": "fine_label",
        "base": "https://hf-mirror.com/datasets/uoft-cs/cifar100/resolve/main/cifar100",
        "shapes": ((50000, 32, 32, 3), (10000, 32, 32, 3)),
    },
}
FILES = {"train": "train-00000-of-00001.parquet", "test": "test-00000-of-00001.parquet"}


def fetch(name: str, url: str, raw: Path) -> Path:
    dest = raw / f"{name}.parquet"
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"{name} 已存在，跳过下载")
        return dest
    print(f"下载 {name} ...", flush=True)
    raw.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total and done % (10 << 20) < (1 << 20):
                    print(f"  {done / 1e6:.0f}/{total / 1e6:.0f} MB", flush=True)
    tmp.rename(dest)
    return dest


def to_arrays(path: Path, label_col: str):
    df = pd.read_parquet(path)
    imgs = np.stack([
        np.asarray(Image.open(io.BytesIO(b["bytes"])).convert("RGB"))
        for b in df["img"]
    ])
    labels = df[label_col].to_numpy().astype(np.uint8)
    return imgs, labels


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=list(SPECS))
    args = ap.parse_args()

    spec = SPECS[args.dataset]
    raw = DATA / spec["raw"]
    npz = DATA / spec["npz"]
    if npz.exists():
        print(f"{npz} 已存在，不用重复转")
        return

    for name, fname in FILES.items():
        fetch(name, f"{spec['base']}/{fname}", raw)

    print("转换 train ...", flush=True)
    tr_x, tr_y = to_arrays(raw / "train.parquet", spec["label_col"])
    print("转换 test ...", flush=True)
    te_x, te_y = to_arrays(raw / "test.parquet", spec["label_col"])

    assert tr_x.shape == spec["shapes"][0], tr_x.shape
    assert te_x.shape == spec["shapes"][1], te_x.shape

    np.savez(npz, train_images=tr_x, train_labels=tr_y,
             test_images=te_x, test_labels=te_y)
    digest = sha256(npz)
    (DATA / f"{args.dataset}.sha256").write_text(digest + "\n", encoding="utf-8")
    print(f"完成：train {tr_x.shape} / test {te_x.shape} -> {npz} "
          f"({npz.stat().st_size / 1e6:.0f} MB)")
    print(f"sha256 {digest}")


if __name__ == "__main__":
    sys.exit(main())
