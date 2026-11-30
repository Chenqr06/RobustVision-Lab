# RobustVision Lab

<sub>[English](README.md) | 简体中文</sub>

![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)
![python](https://img.shields.io/badge/Python-3.13-3776ab?logo=python&logoColor=white)
![license](https://img.shields.io/badge/license-MIT-blue)

CIFAR-10 上的分类器评估框架。七种单一扰动、八种复合扰动，每种五档标定过的强度，
跑满 10000 张测试图。两个骨干网络各三个种子，外加集成和测试时自适应的基线。

四个问题，都用数字回答：各类偏移下准确率掉多少、叠加扰动是不是乘性的、
输入被破坏后置信度还认不认得对错、以及不认得了之后什么东西能救回来。

![robustness](docs/figures/resnet18_robustness.png)

## 结果

### 基线

| | test accuracy | ECE（15 箱） | Brier | AURC |
|---|---|---|---|---|
| ResNet18，种子 42/43/44 | 0.9384 ± 0.0023 | 0.035 | 0.099 | 0.008 |
| ResNet50，种子 42/43/44 | 0.9571 ± 0.0011 | 0.026 | 0.070 | 0.004 |

Brier 是十个类别求和的多分类版，取值范围 0–2，不是二分类那个 0–1。

种子波动 ResNet18 是 0.23 个点，ResNet50 是 0.11。之前有个 ResNet18 seed42
跑出 0.9363，我按那次报了 0.0008 的波动；同配置重训一次是 0.9409，0.0023 就是这么来的。
老实说就是单次测量低估了方差，下面表里 0.5 个点以内的差异都别当真。训练是朴素 SGD +
余弦退火，100 轮：ResNet18 一个种子 24 分钟，ResNet50 约两小时。

### 各类偏移下的准确率

强度拉满时 ResNet18 落在 0.12 到 0.32 之间。按破坏力从小到大：
高斯噪声 0.116、高斯模糊 0.168、运动模糊 0.210、JPEG（quality 2）0.213、
对比度 0.216、遮挡 0.315、亮度 0.316。

亮度和对比度是 S 型曲线：前三档几乎不动（亮度 0.938 → 0.924），最后两档才塌。
这是把 32×32 的图压暗的物理结果，不是档位没标定好。JPEG 到 0.21 见底，
quality 2 已经过了"再压也没东西可压"的位置。

每条曲线按自身损失归一化，"掉多少"和"掉多快"就分开了。运动模糊最陡，
s=0.2 就吃掉总损失的四分之一；亮度到最后一档之前几乎不动。

![归一化破坏速度](docs/figures/resnet18_normalized.png)

### 复合扰动

八种复合，每个模型 120 个点（8 × 5 档 × 3 种子）。ResNet18 的 40 个点里 31 个
高于"各成员准确率相乘"，但平均值掩盖了三种完全不同的情况：

- **含噪声的组合**被乘性模型低估：`noise_jpeg` +0.234、`noise_blur` +0.169、
  `noise_noise` +0.078、`noise_occ` +0.070。
- **模糊加一个光度操作**基本就是乘性的：`blur_motion` +0.038、`blur_bright` −0.009。
- **两个可逆操作叠起来比乘积更糟**：`bright_contrast` −0.060，最差的单点 −0.428。
  变暗和压对比一起上会把 8-bit 的动态范围挤死，第二个操作吃掉的是第一个操作
  刚刚撑住的层级。

最后这条我没预料到。原本的假设是"只有破坏信息的扰动才会超加性"，噪声那几组符合，
`bright_contrast` 不符合——它几乎不破坏信息，却叠得比独立更差。
八个格子才看得清这件事，四个不够。

![复合扰动](docs/figures/resnet18_composite.png)

### 校准

干净 ECE 0.035，看着还行。加噪声到 s=1.0 涨到 0.632，可靠性图上模型在置信度 0.9
处的实际准确率只有 0.13。

![可靠性图](docs/figures/resnet18_reliability.png)

温度缩放，在干净验证集上拟合（T=1.48）：干净 ECE 从 0.032 到 0.008，
但偏移条件下的均值只从 0.553 挪到 0.446。

每个条件单独拟合一个温度——在**加了同样腐蚀的验证集**上拟合，不碰测试集——
偏移均值能到 **0.014**。这看着像彻底修好了，其实不是。温度是保序变换，
改变不了样本的排序，错误检测 AUROC 原始 0.559、校准后 0.563，一动不动。
十一个条件里有六个要 T > 20，那是把输出往均匀分布上压：置信度落到 0.1 附近，
准确率本来也就 0.1，ECE 自然归零，但一个预测都没变。校准得完美，一点用没有。

这才是真正的发现：**光看 ECE 分不清"置信度变诚实了"和"置信度被抹平了"**。
不把 AUROC 摆在旁边，这个数字没法解释。

### 自适应有没有用

最可疑的是 BN 统计量。在被腐蚀的输入上按 batch 重估，不用标签、不用梯度：

| | 准确率 | ECE |
|---|---|---|
| BN 冻结 | 0.221 | 0.556 |
| BN-adapt，逐 batch | **0.476** | **0.342** |

二十行代码、不训练，错误率砍掉一半，是这个仓库里单项收益最大的东西。
`bright_contrast` 从 0.086 到 0.788，`gaussian_blur` 从 0.172 到 0.458。
换成整套测试集累积统计量再评估，结果几乎一样（0.4776 对 0.4759），
所以这是能流式部署的，不是什么 transductive 作弊。

于是"置信度在分布偏移下彻底失效"这句话说得太满了。很大一部分塌掉的是
BN 统计量，不是特征本身丢了信息。这救不了选择性预测——下面的风险-覆盖率曲线
都是在自适应之前算的——但它把诊断改掉了。

### 选择性预测

按置信度排序、保留前 80%，在模型还知道自己不知道什么的时候有用：
干净数据上风险从 0.059 压到 0.01 左右。

一旦模型崩了就不管用。覆盖率 80% 时的风险：`triple` 0.880、`blur_bright` 0.847、
`noise_noise` 0.846、高斯噪声 0.793——而这些条件的准确率是 0.112 到 0.191。
拒绝五分之一几乎没去掉错误，因为被拒的样本和被留的样本置信度差不多。

![风险-覆盖率](docs/figures/resnet18_risk_coverage.png)

### 集成

三个 checkpoint 概率平均。干净准确率 0.941 → 0.948，干净 ECE 0.032 → 0.011，
错误检测 AUROC 0.924 → 0.936。

偏移下准确率基本没用：七种单扰动满强度平均 0.2345 → 0.2300，轻微下降，
落在噪声里。ECE 倒是从 0.560 改善到 0.462。三个在同一份数据上训出来的模型
错在同一批图上，平均一下买到的是校准，不是鲁棒性。打算"集成一下就好了"的人
可以先看这个数字再决定要不要花那几个 GPU 小时。

### 对抗扰动，做个对照

| | 准确率 | ECE |
|---|---|---|
| 干净 | 0.946 | 0.034 |
| FGSM ε=2/255 | 0.440 | 0.456 |
| PGD-10 ε=2/255 | 0.090 | 0.888 |
| PGD-10 ε=4/255 | **0.004** | 0.991 |

在高斯模糊满强度下还能保住 17% 准确率的模型，PGD ε=4/255 只剩 0.4%。
常见腐蚀的鲁棒性和对抗鲁棒性不是一回事，这个仓库只测前者。

### 哪些类先崩

强度 0.6、七种扰动平均的逐类准确率：猫 0.684 和飞机 0.649 最抗打，
狗和汽车 0.474 最差。但同一个条件内部的差距比条件之间还大：
高斯噪声下 `frog` 是 0.970，`dog` 是 0.005。0.19 的总体准确率背后，
是一个还能完美识别某一类、同时彻底丢掉另一类的模型。

![逐类热图](docs/figures/resnet18_per_class.png)

### 模型大小

ResNet50 起点高 2 个点，满强度下平均保持率也更高（0.267 对 0.237）。
但这个平均几乎全靠两行撑着：亮度（0.514 对 0.337）和对比度（0.354 对 0.230）。
把这两行拿掉，排名就反过来了。

![保持率](docs/figures/model_retention.png)

在这个设定下更大的模型不是更鲁棒，而是对整体光度变化更鲁棒、对丢失高频细节
略微更脆——而 32×32 的输入本来就没多少高频细节可丢。

### 方差里有多少是扰动自己的

网格里所有条件都固定一个扰动种子，所以上面的种子波动只覆盖训练。
把三种有随机性的扰动各跑五个种子：

| 扰动 | 准确率 | 5 个种子的 std |
|---|---|---|
| 高斯噪声 | 0.126 | 0.0021 |
| 运动模糊 | 0.206 | 0.0040 |
| 遮挡 | 0.340 | 0.0025 |

比训练种子的波动小，也比要论证的那些差距小，说明"每个条件固定一个扰动种子"
没有扭曲表格。模糊、亮度、对比度、JPEG 本身没有随机性可谈。

## 怎么跑

```bash
python -m venv .venv
.venv/Scripts/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-dev.txt

python scripts/download_data.py                                   # 约 140 MB，生成 data/cifar10.npz
python scripts/train.py --config configs/resnet18.yaml --seed 42   # 24 分钟
python scripts/train.py --config configs/resnet50.yaml --seed 42   # 约 2 小时
python scripts/run_experiment.py --model resnet18 --seed 42        # 整个网格约 8 分钟
python scripts/aggregate.py                                        # 跨种子汇总与作图
python scripts/make_ensemble.py --model resnet18                   # 三个 checkpoint 平均
python scripts/bn_adapt.py --model resnet18 --mode both            # 测试时 BN 自适应
streamlit run app/main.py                                          # 六页界面
pytest                                                             # 77 个测试
```

有 CUDA 就在 CUDA 上跑，没有回落到 CPU，`models.default_device()` 是唯一决定这件事的地方。
扰动在模型所在设备上算，只有随机数在 CPU 上生成，这样同一个种子在任何设备上
都得到同样的腐蚀。`jpeg` 还要回 CPU 编解码，因为 torchvision 0.26 没有批量 JPEG 接口，
它在网格里比别的条件慢一个数量级。

训练每轮都会写 `outputs/checkpoints/<model>_seed<k>_last.pt`（含优化器状态），
`--resume` 能接着跑。这不是装饰：ResNet50 有一次在 Windows 上第 74 轮段错误
（`num_workers=2`），重跑时得用 `--workers 0`。这台机器上 dataloader 在反复跑实验时
还会偶发死锁（GPU 占用掉到 0 但进程还活着），`--workers 0` 是可靠设定，
32×32 的输入下几乎不损失速度。

Windows 上 PyPI 默认的 torch 轮子是纯 CPU 的，用上面那个 index。

## 目录

```
configs/         训练配置
dataio/          CIFAR-10 读取与归一化
models/          骨干网络构建、统一的 predict_proba
perturbations/   7 种单一 + 8 种复合，强度是查表
metrics/         准确率、ECE/MCE/Brier、风险-覆盖率、温度、AUROC、置信区间
experiments/     网格扫描、汇总、作图
app/             Streamlit 界面
scripts/         下载、训练、实验、汇总、集成、自适应
tests/           77 个单元测试
docs/figures/    README 引用的图
outputs/         checkpoint、概率缓存、CSV/JSON 记录（不进版本库）
```

设计决定都写在 [PROJECT_SPEC.md](PROJECT_SPEC.md)：划分方式、强度表、指标定义、
实验矩阵。代码里没有未记录的约定。

## 数据

CIFAR-10，不入库。`scripts/download_data.py` 从 HuggingFace 镜像拉
（`uoft-cs/cifar10`，parquet，走 hf-mirror.com）转成 `data/cifar10.npz`，
184 MB 的 uint8 数组，并把 sha256 写在旁边，每条运行记录都带着同一个摘要。
`cs.toronto.edu` 上的官方包在这台机器上只有 90 KB/s，170 MB 要半小时，
训练得等下载。

代价是 `dataio.CifarArray` 取代了 `torchvision.datasets.CIFAR10`，
少了 pickle 这层，import 时也不会触发下载。数组和官方图是同一批。
在大陆之外可以把官方包放回来。
loader 也接受 `dataset="cifar100"`，训练脚本认这个参数，
但这个仓库没有包含 CIFAR-100 的运行——见下。

## 已知问题

- **只有一个数据集。** 全部在 CIFAR-10 上。CIFAR-100 的支持在数据层和训练配置里
  （`configs/resnet18_c100.yaml`）都有，但那次训练没跑完，所以不做跨数据集结论。
  这是目前最可能被拒稿的地方。
- **两个骨干来自同一族。** ResNet18 和 ResNet50 共享归纳偏置，所以"模型大小"的结论
  讲的是 ResNet 的深度，不是架构本身。
- 强度锚点是先按眼睛定、再按实测准确率调过一轮。CIFAR-10-C 那张表经过的验证多得多。
- 逐条件温度是用来演示"低 ECE 可能是空的"，不是能用的方法：它要求知道测试输入
  来自哪个条件。BN-adapt 没有这个问题。
- 这里的 AURC 从覆盖率 0.01 起积分，不是从 0，和 Geifman 的定义差一个常数，
  不能跨论文直接比。
- 光度类扰动在最后一档的种子波动比别处大，看那几行的时候记得这一点。

## 许可

MIT。
