"""客观的扰动强度度量。档位是人定的，SSIM 说明它们到底有多强。"""

import torch
import torch.nn.functional as F


def _gauss_window(size: int = 11, sigma: float = 1.5, device="cpu", dtype=torch.float32):
    t = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    w = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    w = w / w.sum()
    return (w[:, None] @ w[None, :]).expand(3, 1, size, size).contiguous()


def ssim(x: torch.Tensor, y: torch.Tensor, size: int = 11) -> torch.Tensor:
    """逐图 SSIM，输入是 [0,1] 的 (N,3,H,W)。返回 (N,)。"""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    w = _gauss_window(size, 1.5, x.device, x.dtype)
    pad = size // 2
    mu_x = F.conv2d(x, w, padding=pad, groups=3)
    mu_y = F.conv2d(y, w, padding=pad, groups=3)
    var_x = F.conv2d(x * x, w, padding=pad, groups=3) - mu_x ** 2
    var_y = F.conv2d(y * y, w, padding=pad, groups=3) - mu_y ** 2
    cov = F.conv2d(x * y, w, padding=pad, groups=3) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * cov + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    return (num / den).mean((1, 2, 3))
