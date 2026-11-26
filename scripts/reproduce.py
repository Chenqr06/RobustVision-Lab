"""把汇总表重算一遍，和仓库里存的快照逐格比对。数字对不上就说明代码或数据变了。"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SNAP = ROOT / "docs" / "results"
LIVE = ROOT / "outputs" / "results" / "summary"


def compare(name: str, tol: float) -> tuple[int, float]:
    a = pd.read_csv(SNAP / name)
    b = pd.read_csv(LIVE / name)
    if list(a.columns) != list(b.columns):
        return len(a), float("inf")
    if len(a) != len(b):
        return max(len(a), len(b)), float("inf")
    bad, worst = 0, 0.0
    for col in a.columns:
        if a[col].dtype.kind not in "fc":
            if not (a[col].astype(str) == b[col].astype(str)).all():
                bad += 1
            continue
        diff = (a[col] - b[col]).abs()
        worst = max(worst, float(diff.max()) if len(diff) else 0.0)
        bad += int((diff > tol).sum())
    return bad, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()

    if not SNAP.exists():
        raise SystemExit("还没有快照，先跑：python scripts/snapshot_results.py")
    files = sorted(p.name for p in SNAP.glob("*.csv"))
    if not files:
        raise SystemExit("快照目录是空的")

    failed = 0
    for name in files:
        if not (LIVE / name).exists():
            print(f"{name:28s} 缺文件（先跑 scripts/aggregate.py）")
            failed += 1
            continue
        bad, worst = compare(name, args.tol)
        flag = "OK " if bad == 0 else "DIFF"
        print(f"{name:28s} {flag} 不一致单元格 {bad}，最大偏差 {worst:.2e}")
        failed += bad > 0

    print("\n全部一致" if not failed else f"\n{failed} 个表对不上")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
