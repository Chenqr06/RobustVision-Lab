from .ops import REGISTRY, apply

# 是否毁掉信息（不可逆）决定损伤能不能相加。亮度/对比度是逐像素可逆的，
# 其余五种都会丢掉原图里存在的信息。
LOSSY = {"gaussian_noise", "gaussian_blur", "motion_blur", "occlusion", "jpeg"}

COMPOSITES = {
    # 毁信息 × 毁信息
    "noise_blur": ["gaussian_noise", "gaussian_blur"],
    "noise_occ": ["gaussian_noise", "occlusion"],
    "noise_noise": ["gaussian_noise", "gaussian_noise"],
    "blur_motion": ["gaussian_blur", "motion_blur"],
    "noise_jpeg": ["gaussian_noise", "jpeg"],
    # 可逆 × 毁信息 / 可逆 × 可逆
    "blur_bright": ["gaussian_blur", "brightness"],
    "triple": ["brightness", "contrast", "gaussian_blur"],
    "bright_contrast": ["brightness", "contrast"],
}


def all_lossy(name: str) -> bool:
    """成员是否全部不可逆。"""
    return all(m in LOSSY for m in COMPOSITES[name])


def family(name: str) -> str:
    n_lossy = sum(m in LOSSY for m in COMPOSITES[name])
    return "lossy" if n_lossy == len(COMPOSITES[name]) else "mixed"


class Composite:
    def __init__(self, members):
        if isinstance(members, str):
            if members not in COMPOSITES:
                raise KeyError(f"没有 {members}，可选 {list(COMPOSITES)}")
            members = COMPOSITES[members]
        bad = [m for m in members if m not in REGISTRY]
        if bad:
            raise KeyError(f"未知扰动 {bad}")
        self.members = list(members)

    def __call__(self, x, strength, seed=0):
        # 同一个扰动出现两次时，种子错开，两次是独立的抽样
        for i, name in enumerate(self.members):
            x = apply(name, x, strength, seed=seed + i * 1000)
        return x

    def __repr__(self):
        return f"Composite({' -> '.join(self.members)})"


def build(spec) -> Composite:
    return Composite(spec) if not isinstance(spec, Composite) else spec
