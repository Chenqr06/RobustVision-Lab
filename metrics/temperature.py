import math

import torch
import torch.nn.functional as F


def _logits(probs: torch.Tensor) -> torch.Tensor:
    # log softmax 去掉常数项后与原始 logits 等价，直接拿来做温度缩放没问题
    return torch.log(probs.clamp_min(1e-8))


def fit_temperature(probs: torch.Tensor, y: torch.Tensor,
                    lo: float = 0.5, hi: float = 10.0, steps: int = 241,
                    max_t: float = 50.0) -> float:
    """在验证集上搜一个温度，让 NLL 最小。网格搜索比 LBFGS 稳，代价可忽略。

    对数网格，不是线性；最优落在上界就放大区间重搜，但不超过 max_t。
    上界必须钳住：某些条件下 NLL 的最优解是"把输出压成均匀分布"
    （模型比随机还烂时确实如此），T 会一路涨到 1e5，ECE 掉到 0.01
    纯属因为置信度和准确率一起塌成 1/K，不是校准变好。
    """
    logits = _logits(probs)
    best_t = 1.0
    for _ in range(5):
        best_t, best_nll = 1.0, float("inf")
        for t in torch.logspace(math.log10(lo), math.log10(hi), steps):
            nll = F.cross_entropy(logits / t, y).item()
            if nll < best_nll:
                best_t, best_nll = float(t), nll
        if best_t < hi * 0.95 or hi >= max_t:
            break
        hi = min(hi * 10, max_t)
    return best_t


def apply_temperature(probs: torch.Tensor, t: float) -> torch.Tensor:
    return torch.softmax(_logits(probs) / t, dim=1)


def nll(probs: torch.Tensor, y: torch.Tensor) -> float:
    return F.cross_entropy(_logits(probs), y).item()
