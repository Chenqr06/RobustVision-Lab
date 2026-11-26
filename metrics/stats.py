import numpy as np

from .calibration import reliability_bins


def accuracy_ci(correct: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """正确与否的 0/1 数组，返回准确率的百分位区间。"""
    rng = np.random.default_rng(seed)
    n = len(correct)
    idx = rng.integers(0, n, size=(n_boot, n))
    accs = correct[idx].mean(1)
    lo, hi = np.percentile(accs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _ece_from_arrays(conf: np.ndarray, correct: np.ndarray, n_bins: int) -> float:
    bins = np.clip((conf * n_bins).astype(int), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def ece_ci(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15,
           n_boot: int = 200, alpha: float = 0.05, seed: int = 0):
    """ECE 对分箱和样本量都敏感，重采样比正态近似靠谱。"""
    rng = np.random.default_rng(seed)
    n = len(conf)
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        out[b] = _ece_from_arrays(conf[idx], correct[idx], n_bins)
    lo, hi = np.percentile(out, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
