"""把当前的汇总表存成仓库快照，供 reproduce.py 比对。"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SNAP = ROOT / "docs" / "results"
LIVE = ROOT / "outputs" / "results" / "summary"


def main():
    if not LIVE.exists():
        raise SystemExit("先跑 scripts/aggregate.py")
    SNAP.mkdir(parents=True, exist_ok=True)
    for p in sorted(LIVE.glob("*.csv")):
        shutil.copy2(p, SNAP / p.name)
        print("snapshot", p.name)
    print(f"-> {SNAP}")


if __name__ == "__main__":
    main()
