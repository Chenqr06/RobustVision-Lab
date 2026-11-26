import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from metrics import accuracy_ci, classwise_ece, error_detection_auroc, ece, ssim
from metrics.stats import ece_ci


def _probs(n=2000, k=10, seed=0, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    p = torch.softmax(torch.randn(n, k, generator=g) * scale, 1)
    y = torch.distributions.Categorical(p).sample()
    return p, y


def test_auroc_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    p, y = _probs(seed=1)
    conf, pred = p.max(1)
    expect = sk.roc_auc_score((pred == y).numpy(), conf.numpy())
    assert abs(error_detection_auroc(p, y) - expect) < 1e-6


def test_auroc_is_half_for_uninformative_confidence():
    y = torch.randint(0, 10, (4000,))
    p = torch.full((4000, 10), 0.1)
    # 置信度完全一样时，AUC 应该接近 0.5
    assert abs(error_detection_auroc(p, y) - 0.5) < 0.05


def test_classwise_ece_non_negative_and_bounded():
    p, y = _probs(seed=2)
    v = classwise_ece(p, y, 15)
    assert 0.0 <= v <= 1.0


def test_classwise_ece_is_permutation_invariant():
    # 类别顺序换一下，结果不能变
    p, y = _probs(seed=3)
    perm = torch.randperm(10, generator=torch.Generator().manual_seed(0))
    inv = torch.argsort(perm)
    assert abs(classwise_ece(p, y, 15) - classwise_ece(p[:, perm], inv[y], 15)) < 1e-6


def test_accuracy_ci_brackets_point_estimate():
    correct = np.random.default_rng(0).random(10000) < 0.9
    lo, hi = accuracy_ci(correct)
    assert lo < correct.mean() < hi
    assert hi - lo < 0.02


def test_ece_ci_is_reasonable():
    p, y = _probs(seed=4)
    conf, _ = p.max(1)
    correct = (p.argmax(1) == y).float()
    lo, hi = ece_ci(conf.numpy(), correct.numpy(), n_boot=50)
    assert 0 <= lo <= hi <= 1


def test_ssim_identity_and_ordering():
    x = torch.rand(4, 3, 32, 32)
    assert torch.allclose(ssim(x, x), torch.ones(4), atol=1e-4)
    noisy = (x + 0.5 * torch.randn_like(x)).clamp(0, 1)
    assert (ssim(x, noisy) < 1).all()
