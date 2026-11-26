import numpy as np
import torch


def _bin_index(conf: torch.Tensor, n_bins: int, adaptive: bool) -> torch.Tensor:
    n = conf.numel()
    if not adaptive:
        # 右端点归最后一箱，conf=1.0 不能越界
        return torch.clamp((conf * n_bins).long(), max=n_bins - 1)
    order = torch.argsort(conf, descending=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(n, device=conf.device)
    return torch.clamp(rank * n_bins // n, max=n_bins - 1)


def reliability_bins(probs: torch.Tensor, y: torch.Tensor, n_bins: int = 15,
                     adaptive: bool = False) -> dict:
    conf, pred = probs.max(1)
    correct = (pred == y).float()
    idx = _bin_index(conf, n_bins, adaptive)

    accs = np.zeros(n_bins)
    confs = np.zeros(n_bins)
    counts = np.zeros(n_bins, dtype=np.int64)
    for m in range(n_bins):
        mask = idx == m
        n_m = int(mask.sum())
        counts[m] = n_m
        if n_m:
            accs[m] = correct[mask].mean().item()
            confs[m] = conf[mask].mean().item()

    n = conf.numel()
    gaps = np.abs(accs - confs)
    weights = counts / max(n, 1)
    nonempty = counts > 0
    return {
        "bin_acc": accs,
        "bin_conf": confs,
        "bin_count": counts,
        "ece": float((weights * gaps).sum()),
        "mce": float(gaps[nonempty].max()) if nonempty.any() else 0.0,
        "n": n,
    }


def ece(probs: torch.Tensor, y: torch.Tensor, n_bins: int = 15, adaptive: bool = False) -> float:
    return reliability_bins(probs, y, n_bins, adaptive)["ece"]


def mce(probs: torch.Tensor, y: torch.Tensor, n_bins: int = 15) -> float:
    return reliability_bins(probs, y, n_bins)["mce"]


def brier(probs: torch.Tensor, y: torch.Tensor) -> float:
    # 多分类求和版，范围 [0,2]，别跟二分类的 [0,1] 混
    onehot = torch.nn.functional.one_hot(y, probs.shape[1]).float()
    return ((probs - onehot) ** 2).sum(1).mean().item()


def classwise_ece(probs: torch.Tensor, y: torch.Tensor, n_bins: int = 15) -> float:
    """逐类算二分类 ECE 再平均。ECE 按 top-1 聚合会把某一类的系统性偏差平均掉。"""
    k = probs.shape[1]
    onehot = torch.nn.functional.one_hot(y, k).float()
    total = 0.0
    for c in range(k):
        p = probs[:, c]
        idx = torch.clamp((p * n_bins).long(), max=n_bins - 1)
        gap = 0.0
        for b in range(n_bins):
            m = idx == b
            n_m = int(m.sum())
            if n_m:
                gap += n_m / p.numel() * abs(float(onehot[m, c].mean()) - float(p[m].mean()))
        total += gap
    return total / k


def error_detection_auroc(probs: torch.Tensor, y: torch.Tensor) -> float:
    """用置信度区分"对/错"的 AUC。0.5 等于瞎猜，1.0 表示置信度完全知道自己对不对。"""
    conf, pred = probs.max(1)
    correct = (pred == y)
    order = torch.argsort(conf)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(1, conf.numel() + 1, device=conf.device, dtype=torch.float32)
    n_pos = float(correct.sum())
    n_neg = float(correct.numel() - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # 对的样本置信度应该更高，所以拿"对的"当正类算 Mann-Whitney U
    u = float(ranks[correct].sum()) - n_pos * (n_pos + 1) / 2
    return u / (n_pos * n_neg)
