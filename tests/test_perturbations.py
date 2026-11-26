import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from perturbations import COMPOSITES, REGISTRY, Composite, apply

ALL = list(REGISTRY)


def _img(n=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, 32, 32, generator=g)


@pytest.mark.parametrize("name", ALL)
def test_identity_at_zero(name):
    x = _img(seed=1)
    assert torch.allclose(apply(name, x, 0.0, seed=0), x, atol=1e-6)


@pytest.mark.parametrize("name", ALL)
def test_shape_and_range(name):
    x = _img()
    y = apply(name, x, 1.0, seed=0)
    assert y.shape == x.shape
    assert y.min() >= 0 and y.max() <= 1
    assert not torch.isnan(y).any()


@pytest.mark.parametrize("name", ALL)
def test_does_not_mutate_input(name):
    x = _img(seed=7)
    before = x.clone()
    apply(name, x, 0.8, seed=0)
    assert torch.equal(x, before)


@pytest.mark.parametrize("name", ALL)
def test_same_seed_same_output(name):
    x = _img()
    a = apply(name, x, 0.6, seed=123)
    b = apply(name, x, 0.6, seed=123)
    assert torch.allclose(a, b)


@pytest.mark.parametrize("name", ALL)
def test_changes_pixels(name):
    x = _img()
    y = apply(name, x, 0.6, seed=3)
    assert (y - x).abs().mean() > 1e-4, f"{name} 在 s=0.6 几乎没改动图像"


def test_stronger_means_bigger_change():
    x = _img(seed=5)
    for name in ["gaussian_noise", "brightness", "contrast"]:
        weak = (apply(name, x, 0.2, seed=0) - x).abs().mean()
        strong = (apply(name, x, 1.0, seed=0) - x).abs().mean()
        assert strong > weak, f"{name} 强度加大后变化反而变小"


def test_occlusion_area_grows_with_strength():
    x = torch.ones(1, 3, 32, 32)
    small = (apply("occlusion", x, 0.2, seed=0) != 1).sum()
    large = (apply("occlusion", x, 1.0, seed=0) != 1).sum()
    assert large > small


def test_composite_order_matters():
    x = _img(seed=9)
    a = Composite(["gaussian_noise", "gaussian_blur"])(x, 0.8, seed=0)
    b = Composite(["gaussian_blur", "gaussian_noise"])(x, 0.8, seed=0)
    assert not torch.allclose(a, b, atol=1e-3)


def test_composite_by_name():
    x = _img()
    y = Composite("triple")(x, 0.5, seed=0)
    assert y.shape == x.shape
    assert len(COMPOSITES["triple"]) == 3


def test_unknown_names_raise():
    with pytest.raises(KeyError):
        apply("nope", _img(), 0.5)
    with pytest.raises(KeyError):
        Composite("nope")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_noise_identical_on_gpu():
    # 噪声的随机数固定在 CPU 生成，换设备不能换结果
    x = _img(seed=11)
    a = apply("gaussian_noise", x, 0.6, seed=7)
    b = apply("gaussian_noise", x.cuda(), 0.6, seed=7).cpu()
    assert torch.allclose(a, b, atol=1e-6)


def test_family_split():
    from perturbations.composite import COMPOSITES, family

    assert family("noise_blur") == "lossy"
    assert family("bright_contrast") == "mixed"
    # 每个复合至少有一个成员，且都能查到家
    assert all(family(n) in {"lossy", "mixed"} for n in COMPOSITES)


def test_repeated_member_uses_different_draws():
    # noise_noise 的两次噪声必须是独立的，否则等于只加了一次
    x = _img(seed=13)
    a = apply("noise_noise", x, 0.8) if "noise_noise" in REGISTRY else Composite("noise_noise")(x, 0.8)
    b = apply("gaussian_noise", x, 0.8)
    assert not torch.allclose(a, b, atol=1e-3)
