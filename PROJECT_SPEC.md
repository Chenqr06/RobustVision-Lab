# PROJECT_SPEC — RobustVision Lab

Version 0.1 · 2026-11-24
Status: approved for implementation (Stage 2 onward)

Decisions that are painful to reverse once the code exists.

If something here turns out wrong, change this file before the code.

---

## 1. Scope

Build a reproducible evaluation harness that answers four questions about image
classifiers under perturbation:

| ID | Question | Operationalised as |
|----|----------|--------------------|
| RQ1 | How does accuracy move under different distribution shifts? | 7 single perturbations × 5 strengths × 2 models, reported as accuracy drop vs clean |
| RQ2 | Is a composition of perturbations different from the sum of its parts? | 8 composites vs the product of their single-perturbation accuracies |
| RQ3 | Does confidence track correctness? | ECE, MCE, Brier, reliability diagrams |
| RQ4 | Can rejecting low-confidence predictions cut error? | Risk–coverage curve, AURC, risk at 80/90% coverage |

Non-goals: new architectures, new training methods, adversarial attacks,
state-of-the-art robustness numbers, ImageNet-scale evaluation. This is a
measurement project, not a method project.

---

## 2. Dataset

**CIFAR-10**, downloaded once into a local npz.

- 50,000 train / 10,000 test, 32×32 RGB, 10 classes.
- Split: 45,000 train / 5,000 validation, carved from the 50k with a fixed
  permutation (seed 42). **Test set is touched only for the final tables** —
  no threshold, bin count, or hyper-parameter is tuned on it.
- Preprocessing: `ToTensor()` only. Normalisation uses CIFAR-10 statistics
  (`mean=(0.4914,0.4822,0.4465)`, `std=(0.2023,0.1994,0.2010)`).
- Training augmentation: random crop 32 with padding 4, random horizontal flip.
  No augmentation at evaluation time.

**Data source.** `torchvision`'s default mirror is `cs.toronto.edu`, which
measured ~90 KB/s here — 30+ minutes for 170 MB. A proxy made it worse, 78 B/s.
So `scripts/download_data.py` pulls the HuggingFace mirror of CIFAR-10
(`uoft-cs/cifar10`, parquet, peaked at 2.5 MB/s through hf-mirror.com) and
converts it to `data/cifar10.npz` (uint8, 184 MB). Loading goes through
`dataio.CifarArray` rather than `torchvision.datasets`, which drops the pickle
layer and the download-on-import. The arrays are the same pixels as the
official release; anyone with fast access to the tarball can unpack it and
compare.

Files live under `data/`, never committed (`.gitignore`d).

**Decision: keep 32×32, do not upsample to 224.** Upsampling adds no
information; it only exists to suit ImageNet weights. It also multiplies
inference cost by 49×, and the perturbation grid runs 7×5×2 forward passes over
10,000 images. Training at 32×32 gets ResNet18 to 91.2% test accuracy in 40
epochs — high enough that a perturbation-induced drop means something.

---

## 3. Models

Two backbones, both `torchvision` ImageNet-pretrained:

| Key | Architecture | CIFAR adaptation |
|-----|--------------|------------------|
| `resnet18` | ResNet-18 | `conv1` → 3×3, stride 1, padding 1, bias=False; `maxpool` → Identity |
| `resnet50` | ResNet-50 | same |

The first stem layer is re-initialised because the shape no longer matches;
everything else loads from the checkpoint. ResNet18 came out at **119 of 122
tensors matched**. That number goes into every run record, so it never has to
be re-measured.

`mobilenet_v3_large` is **deferred**. Its stem downsamples 32×32 to 1×1, which
would need stride surgery on three stages. It is listed as optional in the
backlog; adding it is not allowed to block Stages 2–6.

Training recipe (identical across models, only the backbone differs):

```yaml
optimizer: sgd          # momentum 0.9, nesterov, weight_decay 5e-4
lr: 0.1                 # cosine annealing to 0
epochs: 100
batch_size: 128
label_smoothing: 0.0
seed: 42                # 43 and 44 for the other two runs
amp: true               # fp16 autocast
```

40 epochs was not enough. With the cosine schedule stretched over 100 epochs,
ResNet18 reaches **0.9466 validation / 0.9409 test** (seed 42); at 40 epochs the
same recipe stopped at 0.9164, because the learning rate was still near its peak
when training ended. Re-running the identical seed-42 config later produced
0.9466 validation against the 0.9386 first recorded for it, which is why the
three-seed spread is reported as 0.0023 and not 0.0008: a single run of a seed
understates how much it moves.

ResNet50 needs the whole schedule too. An earlier run segfaulted at epoch 74 of
100 (an intermittent Windows fault; the same code ran three ResNet18 runs
without trouble), and the epoch-70 checkpoint it left behind scored 0.9289 —
below ResNet18. Retrained to 100 epochs on the same recipe, three seeds give
**0.9594 / 0.9570 / 0.9594 validation, 0.9571 ± 0.0011 test**, which is what the
final tables use. Training now writes an optimizer-state checkpoint every epoch
and accepts `--resume`; the retrain also used `--workers 0` to dodge the crash.

Both models get three seeds. ResNet50 costs about 2 hours per seed, so that is
6 hours of GPU for a 2-point accuracy difference — but the seed spread turned out
to matter more than expected: on `contrast` at s=1.0 the three ResNet50 runs
disagree by 0.051 (std), an order of magnitude more than on `jpeg` or
`motion_blur` (0.002–0.003). One seed would have reported that row as fact.

Checkpoints land in `outputs/checkpoints/<model>_seed<k>.pt` and are gitignored.
A model is only used in experiments if its validation accuracy is recorded in
the run log; no number is ever hand-written.

---

## 4. Perturbations

All take a float tensor `x ∈ [0,1]` of shape `(N, 3, 32, 32)`, never modify it
in place, and are parameterised by `strength s ∈ [0, 1]`, where `s = 0` is the
identity. The RNG is seeded per call, so the same image gets the same corruption
whichever model is being scored.

Perturbations run **on the model's device**, not on CPU: the batch is moved to
the GPU first and the tensor maths happens there. The one exception is the RNG
draw itself, which stays on CPU — CUDA and CPU do not produce the same stream for
the same seed, and device-dependent noise would silently break the
"same seed, same corruption" contract and invalidate the probability cache.
`jpeg` also returns to CPU for encode/decode because `torchvision` 0.26 has no
batched JPEG path; that makes it the slowest condition in the grid by far.

Strength is a **lookup table, not a formula.** Five anchors at
`s ∈ {0.2, 0.4, 0.6, 0.8, 1.0}`, linearly interpolated in between:

| Key | Operation | s=0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|-----|-----------|-------|-----|-----|-----|-----|
| `gaussian_noise` | additive Gaussian, σ | 0.03 | 0.07 | 0.12 | 0.18 | 0.26 |
| `gaussian_blur` | Gaussian kernel k / σ | 3 / 0.5 | 5 / 0.8 | 7 / 1.2 | 9 / 1.6 | 11 / 2.0 |
| `motion_blur` | directional kernel length | 3 | 5 | 7 | 9 | 11 |
| `brightness` | multiply by factor | 0.94 | 0.82 | 0.62 | 0.38 | 0.16 |
| `contrast` | blend toward mean, factor | 0.90 | 0.74 | 0.55 | 0.33 | 0.12 |
| `occlusion` | grey square, area fraction | 0.03 | 0.08 | 0.16 | 0.28 | 0.44 |
| `jpeg` | quality | 75 | 35 | 15 | 6 | 2 |

Measured accuracy at `s = 1.0` (ResNet18, three seeds): **0.11 – 0.31 for all
seven**. `jpeg` bottoms out at 0.22 with quality 2, and that really is the floor:
quality 1 gives 0.239 on a 2,000-image probe, i.e. further compression stops
destroying information because there is nothing left to destroy at 32×32.

An earlier table stopped at quality 8, which left `jpeg` at 0.405 while
everything else sat near 0.2 — an outlier that made `jpeg` look harmless for no
reason other than the anchor being set too gently. The five anchors were moved
after measuring the curve, not guessed.

**The linear formulas this replaced were broken.** The first version used
`k = 2·round(1+5s)+1` for motion blur, which meant `s = 0.2` already dropped
accuracy from 0.91 to 0.44 while gaussian blur at the same `s` barely moved.
Any cross-perturbation comparison on one chart was unfair. A table with
per-corruption anchors is what CIFAR-10-C does, for the same reason.

**Brightness darkens, it does not brighten.** `factor < 1`. Brightening by
more than ~1.8× saturates most pixels to 255 and stops changing the image, so
the curve flattened out no matter how much strength was added.

Strength grid: `s ∈ {0.2, 0.4, 0.6, 0.8, 1.0}`, plus `s = 0` as the clean
baseline. Every perturbation is applied to the **whole test set**, not a
sample, for RQ1.

Because the absolute damage differs by corruption, RQ1 is also reported as a
**normalised damage curve**: each perturbation's accuracy rescaled so 1.0 is its
clean accuracy and 0.0 is its own `s = 1.0` level. That compares how fast each
one bites, which the raw curves cannot show.

Composites (RQ2), applied in this fixed order:

| Key | Pipeline | Family |
|-----|----------|--------|
| `noise_blur` | `gaussian_noise` → `gaussian_blur` | lossy |
| `noise_noise` | two independent `gaussian_noise` draws | lossy |
| `noise_occ` | `gaussian_noise` → `occlusion` | lossy |
| `noise_jpeg` | `gaussian_noise` → `jpeg` | lossy |
| `blur_motion` | `gaussian_blur` → `motion_blur` | lossy |
| `blur_bright` | `gaussian_blur` → `brightness` | mixed |
| `bright_contrast` | `brightness` → `contrast` | mixed |
| `triple` | `brightness` → `contrast` → `gaussian_blur` | mixed |

`noise_noise` draws its two noise fields from different seeds on purpose: same
seed would make the second addition a near-identity, and the pair would collapse
into one perturbation. `family` is a reporting label only — it is what the
hypothesis predicted, and `bright_contrast` is the cell that broke it.

In a composite, all members share the same `s`. Random-order pipelines are a
backlog item, not part of the main results.

**Why fixed order**: order changes the result (blur-then-noise ≠
noise-then-blur), and only a fixed order gives a reproducible number. Order
sensitivity gets one sentence in the report, not an experiment.

---

## 5. Metrics

Let `p ∈ Δ^9` be the softmax output, `ŷ = argmax p`, `conf = max p`, `y` the
label, `n` the sample count.

**Accuracy** — `mean(ŷ == y)`. Top-1 only; CIFAR-10 has 10 classes so Top-5 is
meaningless here. Also reported: per-class accuracy and the 10×10 confusion
matrix.

**ECE** (expected calibration error), equal-width bins:

```
ECE = Σ_m (|B_m| / n) · |acc(B_m) − conf(B_m)|
```

`M = 15` bins by default, bin index `min(floor(conf · M), M−1)` so that
`conf = 1.0` lands in the last bin instead of an out-of-range 16th. Empty bins
contribute 0. Also report **MCE** (`max` over non-empty bins) and an
**adaptive/equal-frequency ECE**. ECE shifts with bin count, and one number is
easy to over-read.

**Brier score** (multi-class, mean squared error against the one-hot target):

```
Brier = (1/n) Σ_i Σ_k (p_ik − y_ik)²
```

Note this is the *summed* multi-class variant, so its range is `[0, 2]`, not
`[0, 1]`. Spell that out in the README, or anyone who only knows the binary
version will read 0.13 as a bug.

**Risk–coverage** — sort samples by `conf` descending, sweep coverage
`c ∈ {0.01, 0.02, …, 1.00}`, take the top `⌈c·n⌉` samples, define
`risk(c) = 1 − accuracy(accepted)`. Report:

- the full curve (plotted),
- `AURC` = area under `risk(c)`, trapezoid, over `c ∈ [0.01, 1]`,
- `risk@0.8` and `risk@0.9` — single numbers for tables.

Starting at 0.01 instead of 0 matters: `c = 0` means keeping exactly one sample,
so `risk(0)` is either 0 or 1 and the curve opens with a spike that drags the
AURC around by luck. At 0.01 the smallest slice is 100 samples.

Lower AURC is better. A model that is both accurate and well-calibrated gets a
flat curve near its error rate; an overconfident one gets an L-shape.

**Retention** — accuracy under perturbation divided by that model's own clean
accuracy, `acc(s) / acc(0)`:

```
retention(pert, s) = acc_pert(pert, s) / acc_clean
```

Absolute accuracy mixes two things: how good the model is, and how fast it
degrades. ResNet50 starts 2.0 points higher than ResNet18, so a straight
comparison of perturbed accuracies flatters it. Retention isolates the second
quantity. Reported for `s = 1.0` as a bar chart (`model_retention.png`) and as a
column in `summary/e1_mean_std.csv`. Not defined for `acc_clean = 0`, which never
happens here.

---

## 6. Experiments

All runs write one JSON to `outputs/runs/<experiment>/<run_id>.json` and are
launched by a script in `scripts/`, never by hand-editing state in a notebook.

| ID | Content | Inputs | Est. time |
|----|---------|--------|-----------|
| E1 | Single perturbation sweep | 2 models × 7 perturbations × 5 strengths | ~3 min |
| E2 | Composite vs single | 2 models × 8 composites × 5 strengths | ~4 min |
| E3 | Model comparison | aggregates E1/E2 | 0 |
| E4 | Calibration | ECE/MCE/Brier/reliability on clean + worst perturbed | ~1 min |
| E5 | Risk–coverage | AURC + curve per model × condition | ~1 min |
| E6 | Selective prediction under shift | risk@coverage per perturbation type | ~1 min |
| E7 | Post-hoc temperature scaling | fit T on validation, apply to every test condition | <1 min |
| E8 | Per-class and confusion shift | accuracy per class under each perturbation | <1 min |
| E9 | Ensemble | probability average of the three seeds | ~1 min |
| E10 | Perturbation-seed variance | 3 stochastic perturbations × 5 seeds | ~6 min |
| E11 | Per-condition temperature | fit T on a corrupted validation split, report AUROC next to ECE | ~2 min |
| E12 | BN-adapt | recompute BN statistics per test batch, no labels | ~7 min |
| E13 | Adversarial contrast | FGSM and PGD-10 at ε ∈ {1,2,4}/255 | ~2 min |

Time estimates assume a trained checkpoint already exists; they cover inference
only. Training happens once per model (Stage 2). Measured on the 4060 at batch
128: **ResNet18 14.4 s/epoch (100 epochs = 24 min), ResNet50 68 s/epoch (100
epochs ≈ 1 h 55 min)**. The first estimate assumed 32×32 would be slower than it
is; it also assumed ResNet50 would cost roughly the same as ResNet18, which it
does not — 4.7× the epochs, 4.7× the time.

The whole grid (76 conditions, 10,000 images each) ran in about 8 minutes for
ResNet18 and 13 minutes for ResNet50.
`jpeg` dominates that: it round-trips every image through PIL one at a time,
so it costs seconds where the tensor-space perturbations cost milliseconds.

RQ2 needs a reference point, so the report also computes, for each composite,
`Π accuracy of its members` and compares it against the measured composite
accuracy. The gap is the interaction effect. No claim of "composition is worse
than the sum" is made unless that gap is consistent across all five strengths
and both models.

**The interaction effect is reported per strength, never as a five-level mean.**
Averaging it is a mistake this project made and then had to undo. The gap for
`bright_contrast` on CIFAR-10 runs +0.059, +0.055, +0.014, −0.448, +0.019 across
s = 0.2…1.0 — one strong negative level among four mildly positive ones. Its mean
is −0.060 on CIFAR-10 and +0.041 on CIFAR-100, which reads as a sign reversal
between datasets. It is not: the shape is the same in both, and only the depth of
the s = 0.8 trough differs (−0.448 against −0.185). The mean was manufacturing a
finding out of one level. `scripts/interaction_by_strength.py` produces the table
the report should quote.

E11 exists because of a failure worth recording. A single global temperature
leaves most of the shifted miscalibration in place (0.553 -> 0.446), so the
obvious next step is one temperature per condition, fitted on a validation split
corrupted the same way. That takes the average ECE to 0.014 — and changes
nothing else, because temperature is monotone: the error-detection AUROC is
0.559 before and 0.563 after. Six of the eleven conditions want T > 20, which
flattens the output toward uniform, so confidence and accuracy both land near
1/C and ECE goes to zero without a single prediction flipping. Every calibration
table therefore reports AUROC beside ECE, and E11 is labelled a diagnostic, not
a method.

E14 (cross-dataset) runs ResNet18 on CIFAR-100 with the same recipe and grid,
three seeds. It exists to test whether the CIFAR-10 findings are properties of
perturbations or properties of this dataset.

What it found changed the reporting rule rather than confirming a hypothesis.
The first version of the analysis averaged the composite interaction over
severity, which produced a "sign reversal" between datasets: `bright_contrast`
mean −0.060 on CIFAR-10, +0.041 on CIFAR-100. Three seeds on each side show the
mean difference is real and seed-stable (per-seed CIFAR-100 means +0.050, +0.055,
+0.056) and also that it means nothing about structure: the severity profile is
identical on both datasets — positive, a trough at s = 0.8, back to zero — and
only the trough depth differs (−0.448 against −0.178). See the rule below.

What does survive cross-dataset: retention ordering (noise worst, brightness
least, in both), the direction of noise-bearing composites at every severity, and
a much steeper retention drop on 100 classes (2.3% against 13.5% under noise).

E11 exists because of a failure worth recording. A single global temperature
leaves most of the shifted miscalibration in place (0.553 -> 0.446), so the
obvious next step is one temperature per condition, fitted on a validation split
corrupted the same way. That takes the average ECE to 0.014 — and changes
nothing else, because temperature is monotone: the error-detection AUROC is
0.559 before and 0.563 after. Six of the eleven conditions want T > 20, which
flattens the output toward uniform, so confidence and accuracy both land near
1/C and ECE goes to zero without a single prediction flipping. Every calibration
table therefore reports AUROC beside ECE, and E11 is labelled a diagnostic, not
a method.

E14 (cross-dataset) runs ResNet18 on CIFAR-100 with the same recipe and grid.
It exists to test whether the CIFAR-10 findings are properties of perturbations
or properties of this dataset. The answer is mixed and the report says so:
the retention ordering survives (noise worst, brightness least), the retention
magnitude does not (2.3% against 13.5% under noise), and the composite-family
split reverses — `bright_contrast` is −0.060 on CIFAR-10 and +0.041 on CIFAR-100.
That reversal is reported as unexplained. One seed on CIFAR-100 means it could
be seed noise, and no mechanism is claimed.

E12 is the counterweight. Recomputing BatchNorm statistics on the corrupted
input, per batch and without labels, moves accuracy from 0.221 to 0.476 and ECE
from 0.556 to 0.342. Accumulating over the whole test set instead changes
nothing (0.4776 vs 0.4759), so the effect is available to streaming deployment
and is not an artefact of seeing the evaluation set twice.

---

## 7. Interfaces

Fixed now so Stage 2–5 can be written in parallel without merge pain.

```python
# models/base.py
class VisionModel(Protocol):
    name: str
    num_classes: int
    def predict_proba(self, x: Tensor) -> Tensor:   # (N, C) softmax, float32
        ...
    def predict(self, x: Tensor) -> Tensor:         # (N,) int64
        ...

# perturbations/base.py
class Perturbation(Protocol):
    name: str
    def __call__(self, x: Tensor, strength: float, seed: int = 0) -> Tensor:
        ...                                          # (N,3,32,32) in [0,1], returns a new tensor

# perturbations/composite.py
class Composite:
    def __init__(self, members: list[str]) -> None: ...
    def __call__(self, x: Tensor, strength: float, seed: int = 0) -> Tensor: ...

# metrics/classification.py
def accuracy(logits_or_probs: Tensor, y: Tensor) -> float: ...
def confusion_matrix(probs: Tensor, y: Tensor, k: int = 10) -> np.ndarray: ...

# metrics/calibration.py
def ece(probs: Tensor, y: Tensor, n_bins: int = 15, adaptive: bool = False) -> float: ...
def brier(probs: Tensor, y: Tensor) -> float: ...
def reliability_bins(probs: Tensor, y: Tensor, n_bins: int = 15) -> dict: ...

# metrics/selective.py
def risk_coverage(probs: Tensor, y: Tensor, grid: np.ndarray | None = None) -> dict: ...
```

Every function takes `probs` (already softmaxed), not logits. One convention,
applied everywhere.

---

## 8. Run record

```json
{
  "run_id": "e1_resnet18_gaussian_noise_s0.4_seed42",
  "experiment": "E1",
  "model": "resnet18",
  "checkpoint": "outputs/checkpoints/resnet18_seed42.pt",
  "dataset": "cifar10",
  "split": "test",
  "n_samples": 10000,
  "perturbation": {"name": "gaussian_noise", "strength": 0.4, "seed": 42},
  "metrics": {"accuracy": 0.0, "ece15": 0.0, "ece_adaptive": 0.0,
              "brier": 0.0, "aurc": 0.0, "risk_at_0.8": 0.0},
  "config_hash": "sha256:...",
  "git_commit": "abc1234",
  "torch": "2.11.0+cu128",
  "gpu": "RTX 4060 Laptop",
  "timestamp": "2026-11-24T21:30:00+08:00",
  "duration_s": 12.4
}
```

`config_hash` is the SHA-256 of the resolved YAML. Two runs with the same hash
and the same git commit must produce the same metrics; if they don't, that is a
bug, not noise.

---

## 9. Testing

`pytest`, before every commit. These cases have to exist:

| Test | Why |
|------|-----|
| ECE of a perfectly calibrated synthetic set is ≈ 0 | catches bin-boundary mistakes |
| ECE of all-wrong-max-confidence is ≈ 1 | catches sign errors |
| `conf == 1.0` lands in the last bin, not an index error | the classic off-by-one |
| Brier of one-hot perfect predictions is 0, uniform is 0.9 | pins the `[0,2]` range |
| Risk–coverage at `c=1.0` equals `1 − accuracy` | ties the two metrics together |
| AURC is monotone: a strictly better-ranked model has lower AURC | catches a reversed sort |
| Perturbation with `s=0` returns the input unchanged (within 1e-6) | identity contract |
| Same seed → identical perturbed tensor; different seed → different | reproducibility contract |
| `eval()` mode returns identical logits on repeated calls | catches dropout / BN drift |

Perturbation tests run on synthetic tensors; they must not require the dataset
to be downloaded.

---

## 10. Risks

| Risk | Mitigation |
|------|-----------|
| ECE quietly wrong (the most common mistake in this literature) | the calibration tests above, plus a hand-computed 4-sample example |
| Pretrained weights partially discarded at the stem | record the matched-tensor count per run (119/122 for ResNet18); a from-scratch run would quantify the gap |
| CIFAR-10 test set gets used during development | only the validation split is touched before the final tables; each run record names its split |
| Composite interaction claimed without evidence | E2 reports the per-strength gap only; "worse than the sum" needs the gap to hold across 5 strengths × 2 models |
| Report overfitted to a lucky seed | final tables use seeds {42, 43, 44}; measured spread was 0.0008 accuracy, so the seed is not doing any work |
| 8 GB VRAM | batch 128 at 32×32 stays far below the limit — both models trained 100 epochs without pressure |

## 11. Acceptance

Stage is done when, on a fresh clone:

1. `pip install -r requirements.txt` + torch cu128, then
2. `python scripts/download_data.py` fetches CIFAR-10, then
3. `python scripts/train.py --config configs/resnet18.yaml` produces a
   checkpoint with validation accuracy recorded, then
4. `python scripts/run_experiment.py --experiment E1` writes JSON records, then
5. `streamlit run app/main.py` shows the results without crashing, then
6. `pytest` is green.

Every number in the README comes from a run record in `outputs/runs/`.

---

## 12. Backlog (not now)

- `mobilenet_v3_large` (stem surgery)
- random-order composites
- CIFAR-10-C as an external, published shift baseline
- temperature scaling as a post-hoc calibration baseline
- confidence histogram on the app's Overview page
- ablation: same recipe trained from scratch, to price the pretrained init
