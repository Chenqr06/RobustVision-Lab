# RobustVision Lab

<sub>English | [简体中文](README.zh-CN.md)</sub>

![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)
![python](https://img.shields.io/badge/Python-3.13-3776ab?logo=python&logoColor=white)
![license](https://img.shields.io/badge/license-MIT-blue)

An evaluation harness for image classifiers on CIFAR-10, with a CIFAR-100
replication. Seven perturbations and eight composites, five calibrated severity
levels each, over the full 10,000 image test set. Two backbones, three seeds
each, plus ensembles and test-time adaptation baselines.

It answers four questions with numbers: how far accuracy falls under each kind of
shift, whether stacked perturbations behave multiplicatively, whether confidence
still tracks correctness once the input is degraded, and what actually recovers
it when it does not.

![robustness](docs/figures/resnet18_robustness.png)

Plots are drawn per run and the title says which one; the tables are three-seed
means, so a curve and a table row can differ by about a point.

## Results

### Baselines

| | test accuracy | ECE (15 bins) | Brier | AURC |
|---|---|---|---|---|
| CIFAR-10, ResNet18, seeds 42/43/44 | 0.9384 ± 0.0023 | 0.035 | 0.099 | 0.008 |
| CIFAR-10, ResNet50, seeds 42/43/44 | 0.9571 ± 0.0011 | 0.026 | 0.070 | 0.004 |
| CIFAR-100, ResNet18, seeds 42/43/44 | 0.7712 ± 0.0056 | 0.057 | 0.326 | 0.062 |

Brier is summed over the ten classes, so its range is 0–2 rather than the 0–1 of
the binary version.

Seed spread is 0.23 points for ResNet18 and 0.11 for ResNet50. An earlier
ResNet18 run of seed 42 came in at 0.9363 and I reported 0.0008 spread off it;
retraining the same config gave 0.9409, which is where the 0.0023 comes from.
The honest read is that seed 42 has more variance than one run suggests, and
per-point differences under about 0.5 points in the tables below are not
meaningful. Training is plain SGD with cosine decay, 100 epochs: 24 minutes per
ResNet18 seed, about two hours per ResNet50.

### Accuracy under shift

At severity 1.0 ResNet18 lands between 0.12 and 0.32. Ascending order of damage:
gaussian noise 0.116, gaussian blur 0.168, motion blur 0.210, jpeg 0.213
(quality 2), contrast 0.216, occlusion 0.315, brightness 0.316.

Brightness and contrast follow an S-curve: almost nothing through the first three
levels (0.938 → 0.924 for brightness), a moderate step at 0.8 (0.858 for
brightness, 0.800 for contrast), then most of the damage in the last one (0.316
and 0.216). That is the physics of darkening a 32×32 image. JPEG bottoms out at
0.21; quality 2 is already past the point where further compression destroys
anything.

Normalising each curve by its own damage separates "how much breaks" from "how
fast it breaks". Motion blur is the steepest, losing a quarter of its total
damage by s=0.2; brightness loses almost nothing before the last level.

![normalized damage](docs/figures/resnet18_normalized.png)

### Composites

Eight composites, 120 points per model (8 × 5 levels × 3 seeds). The interaction
is defined as measured composite accuracy minus the product of its members'
accuracies, so positive means the stack is worse than independence.

**It has to be read per severity level.** Averaging it across the five levels was
a mistake this repo made in an earlier revision and had to retract. Here is
`bright_contrast` both ways:

| severity | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | mean |
|---|---|---|---|---|---|---|
| CIFAR-10 | +0.059 | +0.055 | +0.014 | **−0.448** | +0.019 | −0.060 |
| CIFAR-100 | +0.174 | +0.160 | +0.085 | **−0.178** | −0.010 | +0.046 |

The means have opposite signs, and that part is reproducible: it holds across
three seeds on both datasets (per-seed means for CIFAR-100 are +0.050, +0.055,
+0.056). But it is not a sign reversal in the sense that matters, because the
shape is the same in both — mildly positive at low severity, a trough at 0.8,
back to zero at 1.0 — and the only difference is how deep that trough goes.
−0.448 against −0.178 is what flips the average of four positive numbers over
zero. Quoting the mean turned one level into a cross-dataset contradiction that
does not exist.

Read per level, the composites fall into two groups:

- **Noise-bearing**: positive at every level, peaking in the middle.
  `noise_jpeg` runs +0.078 / +0.288 / +0.347 / +0.240 / +0.169 on CIFAR-10.
  Additive noise and a second destroyer overlap, so the joint hit is smaller than
  independence would predict.
- **`bright_contrast`**: positive until 0.6, then a trough at 0.8 worth −0.448.
  At that level brightness multiplies by about 0.35 and contrast by 0.28, so the
  pixel distribution gets squeezed into a narrow band and 8-bit quantisation eats
  the rest. It is a dynamic-range cliff, which is why it shows up at one
  severity and nowhere else.

The three-regime story from the previous revision — "reversible ops stack worse,
lossy ops stack better" — is withdrawn. It was built from means of a quantity
that is not stable across severity.

![composites](docs/figures/resnet18_composite.png)

### Calibration

Clean ECE is 0.035, which looks fine. Under gaussian noise at s=1.0 it reaches
0.632, and the reliability curve shows the model claiming 0.9 confidence at 0.13
accuracy.

![reliability](docs/figures/resnet18_reliability.png)

Temperature scaling, fitted on the clean validation split (T=1.48), takes clean
ECE from 0.032 to 0.008 but only moves the shifted average from 0.553 to 0.446.

Fitting a separate temperature per condition — on a validation set corrupted the
same way, never on test — takes the shifted average to **0.014**. That looks like
a complete fix and is not one. Temperature is a monotone transform, so it cannot
change which samples get ranked above which; the error-detection AUROC stays at
0.559 raw and 0.563 after. Six of the eleven conditions want T > 20, which flattens
the output toward uniform: confidence falls to about 0.1 and accuracy is already
about 0.1, so ECE goes to zero without a single prediction changing. A perfectly
calibrated, perfectly useless model.

Read that as the real finding: ECE alone cannot distinguish "confidence is now
honest" from "confidence has been erased". Report AUROC next to it or the number
is not interpretable.

### Does adaptation help?

Batch-norm statistics are the obvious suspect. Recomputing them on the corrupted
input, per batch, no labels, no gradients:

| | accuracy | ECE |
|---|---|---|
| frozen BN | 0.221 | 0.556 |
| BN-adapt, per batch | **0.476** | **0.342** |

Halving the error with twenty lines and no training is the largest single effect
in this repo. `bright_contrast` goes from 0.086 to 0.788, `gaussian_blur` from
0.172 to 0.458. Accumulating statistics over the whole test set instead of per
batch changes nothing (0.4776 vs 0.4759), so it works as streaming adaptation —
one batch in, one prediction out, no need to hold the test set.

So "confidence collapses under distribution shift" was too strong. Most of the
collapse is BN statistics drifting; the features still carry the information.
This does not rescue selective prediction — the risk-coverage curves below are
computed before adaptation — but it changes the diagnosis.

### Selective prediction

Sorting by confidence and keeping the top 80% works while the model still knows
what it does not know. Clean data: risk falls from 0.059 to about 0.01.
Corrupted, it stops working. Risk at 80% coverage: `triple` 0.880, `blur_bright`
0.847, `noise_noise` 0.846, gaussian noise 0.793 — against accuracies of
0.112–0.191. Rejecting one image in five removes almost no errors, because the
rejected samples and the kept ones carry near-identical confidence.

![risk-coverage](docs/figures/resnet18_risk_coverage.png)

### Ensembling

Three checkpoints, probability-averaged. Clean accuracy 0.941 → 0.948, clean ECE
0.032 → 0.011, error-detection AUROC 0.924 → 0.936.

Under shift it does almost nothing for accuracy: 0.2345 → 0.2300 averaged over
the seven single perturbations at s=1.0, which is a slight loss and inside the
noise. ECE improves 0.560 → 0.462. Three models trained on the same data make
correlated mistakes; averaging buys calibration, not robustness. Anyone planning
to "just ensemble it" should see this number before spending the GPU hours.

### Adversarial, for contrast

| | accuracy | ECE |
|---|---|---|
| clean | 0.946 | 0.034 |
| FGSM ε=2/255 | 0.440 | 0.456 |
| PGD-10 ε=2/255 | 0.090 | 0.888 |
| PGD-10 ε=4/255 | **0.004** | 0.991 |

A model that keeps 17% of its accuracy under gaussian blur at severity 1.0 keeps
0.4% under PGD at ε=4/255. Common-corruption robustness and adversarial
robustness are separate axes; this repo measures the first.

### Which classes break first

Per-class accuracy at severity 0.6, averaged over the seven perturbations: cat
0.684 and airplane 0.649 hold up best, dog and automobile 0.474 worst. The spread
inside a single condition is bigger than between conditions: under gaussian noise
`frog` scores 0.970 while `dog` scores 0.005. A aggregate accuracy of 0.19 is
hiding a model that still recognises one class perfectly and has completely lost
another.

![per-class](docs/figures/resnet18_per_class.png)

### Model size

ResNet50 starts 2 points higher and keeps a larger share of its accuracy on
average (0.267 vs 0.237 retention at s=1.0). That average comes almost entirely
from two perturbations: brightness (0.514 vs 0.337) and contrast (0.354 vs 0.230).
Drop those two rows and the ranking reverses.

![retention](docs/figures/model_retention.png)

Bigger buys robustness to global photometric change and costs a little on losing
high-frequency detail, which is what a 32×32 input has little of to begin with.

### A second dataset

ResNet18 on CIFAR-100, same recipe, three seeds: clean 0.771 ± 0.006. Two things
change and one claim needs revising. Both columns below are three-seed means
divided by their own three-seed clean accuracy, so the two datasets are computed
the same way.

| perturbation, s=1.0 | CIFAR-10 acc | retention | CIFAR-100 acc | retention |
|---|---|---|---|---|
| gaussian noise | 0.116 | 0.124 | 0.018 | **0.023** |
| gaussian blur | 0.168 | 0.179 | 0.039 | 0.050 |
| jpeg | 0.213 | 0.227 | 0.039 | 0.050 |
| motion blur | 0.210 | 0.224 | 0.060 | 0.078 |
| contrast | 0.216 | 0.230 | 0.104 | 0.135 |
| occlusion | 0.315 | 0.335 | 0.118 | 0.153 |
| brightness | 0.316 | 0.337 | 0.199 | 0.258 |

A hundred-way problem is far more brittle in relative terms: noise leaves 2.3% of
accuracy against 12.4% on ten classes. The ordering of perturbations survives —
noise worst, brightness best, in both.

Calibration looks *better* on CIFAR-100 (shifted ECE 0.370 against 0.553) and
this is an artefact of the class count. With 100 classes the model's clean
confidence is already low, so there is less room to be overconfident. Same
reason the fitted temperature is 1.13 instead of 1.48. ECE across datasets with
different class counts is not comparable.

**The composite numbers hold up. What had to change is how they were
summarised.** The previous revision of this README split the composites into
three regimes and reported a cross-dataset sign reversal. Both claims came from
averaging the interaction effect over severity, which is the mistake the
composites section now documents. Read per level:

- Noise-bearing composites are positive at every level on both datasets, peaking
  mid-range on CIFAR-10 and at low severity on CIFAR-100. This one holds.
- `bright_contrast` has the same shape on both — positive, a trough at s=0.8, back
  to zero — with the trough deeper on CIFAR-10 (−0.448 against −0.178). The mean
  difference is real and seed-stable, but it is a difference in one level's depth,
  not in structure.
- `triple` genuinely differs in shape: CIFAR-10 dips to −0.094 at mid severity,
  CIFAR-100 is positive everywhere except −0.031 at s=0.6. With three seeds and
  five levels I am not going to call either of them a property of the dataset.

So: no three-regime rule, and no reversal. What survives is narrower and, I think,
more useful — the interaction effect is a function of severity, and any claim
that ignores severity is an artefact of averaging.

![cifar100 robustness](docs/figures/cifar100_robustness.png)

### How much of the variance is the perturbation

All grid conditions use one perturbation seed, so the seed spread above covers
training only. Re-running the three stochastic perturbations with five seeds
each:

| perturbation | accuracy | std over 5 seeds |
|---|---|---|
| gaussian noise | 0.126 | 0.0021 |
| motion blur | 0.206 | 0.0040 |
| occlusion | 0.340 | 0.0025 |

Small against the training-seed spread and small against the gaps being claimed,
so the deterministic-per-seed design is not distorting the tables. Blur,
brightness, contrast and jpeg have no randomness to vary.

## Running it

```bash
python -m venv .venv
.venv/Scripts/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-dev.txt

python scripts/download_data.py                                   # ~140 MB, builds data/cifar10.npz
python scripts/download_data.py --dataset cifar100                 # same mirror, ~140 MB
python scripts/train.py --config configs/resnet18.yaml --seed 42   # 24 min
python scripts/train.py --config configs/resnet50.yaml --seed 42   # about 2 h
python scripts/run_experiment.py --model resnet18 --seed 42        # full grid, ~8 min
python scripts/run_experiment.py --model resnet18 --seed 42 --dataset cifar100
python scripts/aggregate.py                                        # cross-seed tables and figures
python scripts/make_ensemble.py --model resnet18                   # 3-checkpoint average
python scripts/bn_adapt.py --model resnet18 --mode both            # test-time BN
streamlit run app/main.py                                          # six-page UI
pytest                                                             # 77 tests
```

Everything runs on CUDA if available and falls back to CPU otherwise;
`models.default_device()` is the single place that decides. Perturbations are
applied on the model's device, except the RNG draw, which stays on CPU so the
same seed gives the same corruption on any device. `jpeg` round-trips through CPU
because torchvision 0.26 has no batched JPEG path — it is the slowest condition
in the grid by an order of magnitude.

Training writes `outputs/checkpoints/<model>_seed<k>_last.pt` every epoch,
optimizer state included, so `--resume` picks up after a crash. That is not
decoration: ResNet50 segfaulted at epoch 74 once on Windows with
`num_workers=2`, and the re-run needed `--workers 0`. On this machine the
dataloader also deadlocks occasionally with `num_workers>0` under repeated
experiment runs; `--workers 0` is the reliable setting and costs almost nothing
at 32×32.

On Windows, the default PyPI wheel for torch is CPU-only. Use the index above.

## Layout

```
configs/         training configuration
dataio/          CIFAR-10 loading and normalisation
models/          backbone construction, uniform predict_proba
perturbations/   7 single + 8 composite, severity as a lookup table
metrics/         accuracy, ECE/MCE/Brier, risk-coverage, temperature, AUROC, CI
experiments/     grid sweep, aggregation, plots
app/             Streamlit UI
scripts/         download, train, experiment, aggregate, ensemble, adaptation
tests/           77 unit tests
docs/figures/    figures used by the READMEs
outputs/         checkpoints, cached probabilities, CSV/JSON records (gitignored)
```

Design decisions live in [PROJECT_SPEC.md](PROJECT_SPEC.md): split, severity
table, metric definitions, experiment matrix. Nothing in the code is an
undocumented convention.

## Data

CIFAR-10. Nothing under `data/` is committed. `scripts/download_data.py` pulls
the HuggingFace mirror
(`uoft-cs/cifar10`, parquet, via hf-mirror.com) and converts it to
`data/cifar10.npz`, 184 MB of uint8 arrays, writing the sha256 next to it so
every run record carries the same digest. The official tarball on
`cs.toronto.edu` measured 90 KB/s from this machine, thirty minutes for 170 MB,
which made training wait on a download.

Consequence: `dataio.CifarArray` replaces `torchvision.datasets.CIFAR10`, so
there is no pickle layer and no download on import. The arrays are the same
images. Outside mainland China you can restore the official tarball instead.
The loader also accepts `dataset="cifar100"`; `scripts/download_data.py
--dataset cifar100` builds `data/cifar100.npz` from the same mirror, and
`configs/resnet18_c100.yaml` trains on it. Checkpoints and result directories
carry a `cifar100_` prefix so the two datasets never collide (they did once, and
the CIFAR-10 checkpoint was overwritten).

## Limitations

- **CIFAR-100 is ResNet18 only.** Three seeds, but no ResNet50 counterpart, so
  the model-size conclusions stay single-dataset. The clean/retention gap between
  the two datasets is far too large to be seed noise; the composite differences
  are described level by level, because summarising them is what went wrong
  before.
- **Two backbones from the same family.** ResNet18 and ResNet50 share an
  inductive bias, so "model size" conclusions are about ResNet depth.
- Severity anchors were picked by eye, then adjusted once against measured
  accuracy. CIFAR-10-C's severity table went through far more validation.
- Per-condition temperature is a demonstration that low ECE can be vacuous, not a
  method you could ship: it requires knowing which condition the test input came
  from. BN-adapt does not have that problem.
- AURC here integrates from coverage 0.01, not 0, so it differs from the Geifman
  definition by a constant and should not be compared across papers.
- Photometric perturbations have larger seed spread at the last level than
  everything else. Read those rows with the spread in mind.

## License

MIT.
