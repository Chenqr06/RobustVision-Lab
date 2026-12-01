import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dataio.cifar import CLASSES, load_npz
from perturbations import REGISTRY, Composite, apply
from perturbations.composite import COMPOSITES

OUT = ROOT / "outputs"
RES = OUT / "results"
FIG = OUT / "figures"

st.set_page_config(page_title="RobustVision Lab", page_icon="◼", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; max-width: 1150px;}
      div[data-testid="stMetricValue"] {font-size: 1.5rem;}
      h1 {font-size: 1.7rem; margin-bottom: .2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def read_csv(path: str) -> pd.DataFrame:
    p = Path(path)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data
def available_models() -> list[str]:
    if not RES.exists():
        return []
    return sorted([d.name for d in RES.iterdir() if (d / "e1_single.csv").exists()])


@st.cache_resource
def test_images(n: int = 8):
    try:
        _, _, te_x, te_y = load_npz(ROOT / "data")
    except FileNotFoundError:
        return None, None
    # npz 里是 NHWC 的 uint8，扰动算子要 NCHW 的 float，这里顺手换过来
    x = torch.from_numpy(te_x[:n]).permute(0, 3, 1, 2).float() / 255.0
    return x, torch.from_numpy(te_y[:n]).long()


def to_pil(x: torch.Tensor, size: int = 128) -> Image.Image:
    arr = (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr).resize((size, size), Image.NEAREST)


def show_png(path: Path, caption: str = ""):
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"{path.name} not generated yet. Run scripts/run_experiment.py first.")


def fig_path(run: str, kind: str) -> Path:
    # run 目录叫 resnet18_seed42，图叫 resnet18_s42_*.png
    return FIG / f"{run.replace('_seed', '_s')}_{kind}.png"


def dataset_of(run: str) -> str:
    return "cifar100" if run.startswith("cifar100_") else "cifar10"


def dataset_name(run: str) -> str:
    return "CIFAR-100" if dataset_of(run) == "cifar100" else "CIFAR-10"


def run_label(run: str) -> str:
    if "_seed" not in run:
        return run
    m, s = run.rsplit("_seed", 1)
    m = m.replace("cifar100_", "")
    return f"{dataset_name(run)} · {m} · seed {s}"


models = available_models()
if not models:
    st.warning("Nothing under outputs/results. Run: python scripts/run_experiment.py --model resnet18")
    st.stop()

st.sidebar.title("RobustVision Lab")
page = st.sidebar.radio("Page", [
    "Overview", "Image Perturbation", "Model Comparison",
    "Calibration", "Selective Prediction", "Experiment History",
])
model = st.sidebar.selectbox("run", models, format_func=run_label)
st.sidebar.caption(f"{dataset_name(model)} test set, 10,000 images · run {run_label(model)}")

e1 = read_csv(RES / model / "e1_single.csv")

if page == "Overview":
    st.title("Overview")
    clean_df = read_csv(RES / model / "e0_clean.csv")
    if len(clean_df):
        r = clean_df.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy (clean)", f"{float(r.accuracy):.3f}")
        c2.metric("ECE (15 bins)", f"{float(r.ece15):.3f}")
        c3.metric("Brier", f"{float(r.brier):.3f}")
        c4.metric("AURC", f"{float(r.aurc):.3f}")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("MCE", f"{float(r.mce):.3f}")
        d2.metric("classwise ECE", f"{float(r.cw_ece):.4f}")
        d3.metric("error-detection AUROC", f"{float(r.auroc_err):.3f}")
        d4.metric("NLL", f"{float(r.nll):.3f}")
        st.caption(
            "Low ECE does not mean the confidence is useful: temperature scaling "
            "pushes ECE to 0.01 while AUROC does not move. Read the two together."
        )

    st.subheader("Single perturbations")
    show_png(fig_path(model, "robustness"))

    st.subheader("Normalised damage speed")
    show_png(fig_path(model, "normalized"),
             "each curve divided by its own loss at s=1.0, so it shows how fast it falls")

    st.subheader("Most and least robust condition")
    if len(e1):
        worst = e1.loc[e1.accuracy.idxmin()]
        best = e1.loc[e1.accuracy.idxmax()]
        a, b = st.columns(2)
        a.metric("worst", f"{worst.perturbation} s={worst.strength}", f"{worst.accuracy:.3f}")
        b.metric("best", f"{best.perturbation} s={best.strength}", f"{best.accuracy:.3f}")

elif page == "Image Perturbation":
    st.title("Image Perturbation")
    imgs, labels = test_images()
    if imgs is None:
        st.error("data/cifar10.npz not found. Run scripts/download_data.py first.")
        st.stop()

    left, right = st.columns([1, 3])
    with left:
        idx = st.slider("image index", 0, len(imgs) - 1, 0)
        kind = st.radio("kind", ["single", "composite"])
        pool = list(REGISTRY) if kind == "single" else list(COMPOSITES)
        name = st.selectbox("perturbation", pool)
        s = st.slider("strength", 0.0, 1.0, 0.6, 0.1)
        seed = st.number_input("seed", 0, 9999, 42, step=1)

    x = imgs[idx:idx + 1]
    with right:
        st.caption(f"true label: {CLASSES[int(labels[idx])]}")
        cols = st.columns(4, gap="small")
        cols[0].image(to_pil(x[0]), caption="original")
        for i, sd in enumerate([seed, seed + 1, seed + 2], start=1):
            y = apply(name, x, s, seed=sd) if kind == "single" else Composite(name)(x, s, seed=sd)
            cols[i].image(to_pil(y[0]), caption=f"seed {sd}")

elif page == "Model Comparison":
    st.title("Model Comparison")
    # 两个数据集的准确率不在一个量级，混着比没有意义
    ds = st.radio("dataset", ["cifar10", "cifar100"], horizontal=True,
                  format_func=lambda d: "CIFAR-10" if d == "cifar10" else "CIFAR-100")
    pool = [m for m in models if dataset_of(m) == ds]
    if len(pool) < 2:
        st.info(f"Only one run on {ds}. Train the other seeds and this page fills itself.")
    default = [m for m in pool if m.endswith("seed42")][:2] or pool[:2]
    chosen = st.multiselect("runs to compare", pool, default=default, format_func=run_label)
    rows = []
    for m in chosen:
        df = read_csv(RES / m / "e1_single.csv")
        if len(df):
            rows.append(df.assign(run=run_label(m)))
    if rows:
        all_e1 = pd.concat(rows)
        pick = st.multiselect("perturbation", sorted(all_e1.perturbation.unique()),
                              default=sorted(all_e1.perturbation.unique())[:3])
        if pick:
            sub = all_e1[all_e1.perturbation.isin(pick)]
            pivot = sub.pivot_table(index="strength", columns=["perturbation", "run"],
                                    values="accuracy")
            # line_chart 吃不了 MultiIndex 列，拍平成 "扰动 · 模型@种子"
            short = {m: f"{m.replace('cifar100_', '').replace('_seed', '@')}" for m in chosen}
            pivot.columns = [f"{p} · {short.get(m, m)}" for p, m in pivot.columns]
            st.line_chart(pivot)
        base = {run_label(m): read_csv(RES / m / "e0_clean.csv") for m in chosen}
        clean = {k: float(v.accuracy[0]) for k, v in base.items() if len(v)}
        tail = all_e1[all_e1.strength == 1.0].pivot_table(index="perturbation", columns="run",
                                                          values="accuracy")
        st.caption("accuracy at s=1.0, retention from its own clean accuracy in brackets")
        show = tail.copy()
        for c in show.columns:
            show[c] = [f"{v:.3f} ({v / clean[c]:.2f})" if c in clean else f"{v:.3f}"
                       for v in tail[c]]
        st.dataframe(show, width="stretch")

elif page == "Calibration":
    st.title("Calibration")
    show_png(fig_path(model, "reliability"), "clean data against the worst perturbed condition")
    e4 = read_csv(RES / model / "e4_reliability.csv")
    if len(e4):
        conds = e4.condition.unique().tolist()
        cond = st.selectbox("condition", conds)
        sub = e4[e4.condition == cond][["bin", "count", "bin_conf", "bin_acc"]]
        st.dataframe(sub, width="stretch", hide_index=True)
        st.caption(
            "ECE is sensitive to binning, so MCE and adaptive ECE are reported next to it. "
            "The further bin_acc sits below bin_conf, the more overconfident the model is."
        )

    e7 = read_csv(RES / model / "e7_temperature.csv")
    if len(e7):
        st.subheader("Post-hoc temperature scaling")
        t = float(e7.temperature.iloc[0])
        st.caption(f"T = {t:.2f} fitted on the clean validation split, applied to every test condition")
        show = e7[["condition", "accuracy", "ece_before", "ece_after"]].copy()
        for c in ("accuracy", "ece_before", "ece_after"):
            show[c] = show[c].round(3)
        show["drop"] = (e7.ece_before - e7.ece_after).round(3)
        st.dataframe(show, width="stretch", hide_index=True)
        clean_row = e7[e7.condition == "clean"].iloc[0]
        st.markdown(
            f"Clean ECE goes from {clean_row.ece_before:.3f} to {clean_row.ece_after:.3f}, "
            f"which looks like a fix. The worst condition only moves from "
            f"{e7.ece_before.max():.3f} to {e7.loc[e7.ece_before.idxmax(), 'ece_after']:.3f} — "
            "one scalar temperature cannot repair overconfidence under shift."
        )

elif page == "Selective Prediction":
    st.title("Selective Prediction")
    show_png(fig_path(model, "risk_coverage"), "risk-coverage after rejecting the least confident samples")
    e6 = read_csv(RES / model / "e6_selective.csv")
    if len(e6):
        st.subheader("Selective prediction at strength 0.6")
        show = e6.copy()
        for c in ("accuracy", "risk_at_0.8", "risk_at_0.9", "aurc"):
            show[c] = show[c].round(4)
        st.dataframe(show, width="stretch", hide_index=True)
        st.caption("risk@0.8 is the error rate left after keeping the most confident 80%.")

else:
    st.title("Experiment History")
    run_files = sorted((OUT / "runs").rglob("*.json"))
    if not run_files:
        st.info("No records under outputs/runs yet.")
    else:
        st.caption(f"{len(run_files)} records, all written by scripts, none typed by hand")
        kinds = sorted({p.parent.name for p in run_files})
        kind = st.selectbox("experiment", kinds)
        files = [p for p in run_files if p.parent.name == kind]
        df = pd.DataFrame([pd.read_json(p, typ="series") for p in files])
        drop = [c for c in ("config", "metrics") if c in df.columns]
        st.dataframe(df.drop(columns=drop), width="stretch", hide_index=True)
