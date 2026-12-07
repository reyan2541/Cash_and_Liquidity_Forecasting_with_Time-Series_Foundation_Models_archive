"""Stage 9: report figures (written to results/figures and report/figures)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import glob

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, metrics, store
from src.evaluation import Evaluator, label
from src.plotting import PALETTE, style

style()
ev = Evaluator()
KEY = [m for m in ["seasonal_naive", "ets", "arima", "lightgbm", "chronos_bolt_small_zs", "chronos_bolt_small_ft",
                   "chronos2_zs", "chronos2_ft", "chronos2_ft_cov"] if store.exists(m)]


def save(fig, name):
    fig.tight_layout()
    for d in (config.FIGURES, config.REPORT_FIGURES):
        fig.savefig(d / f"{name}.pdf")
    fig.savefig(config.FIGURES / f"{name}.png", dpi=150)
    plt.close(fig)
    print("saved", name)


def ls(m):
    return dict(color=PALETTE.get(m, None), lw=1.6 if "chronos2" in m else 1.1,
                ls="--" if m in ("seasonal_naive", "ets", "arima", "lightgbm") else "-")


# ---- Fig: accuracy by horizon + cost sensitivity -------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
ax = axes[0]
hs = np.arange(1, config.HORIZON + 1)
for m in KEY:
    e = ev.scaled_errors(m)
    per_h = np.nanmean(e, axis=(0, 1))
    wk = pd.Series(per_h).rolling(7, center=True, min_periods=1).mean()
    ax.plot(hs, wk, label=label(m), **ls(m))
ax.set_xlabel("forecast horizon (days)")
ax.set_ylabel("scaled MAE (7-day rolling)")
ax.set_title("(a) Accuracy by horizon, 3 test origins")
ax.set_ylim(top=2.45)
ax.legend(fontsize=5.5, frameon=False, ncol=2, loc="upper right", columnspacing=0.8, handlelength=1.6)
ax = axes[1]
qls = [0.5, 0.6, 0.7, 0.8, 0.9]
ratios = [q / (1 - q) for q in qls]
for m in KEY:
    cc = ev.cost_curve(m, qls)
    ax.plot(ratios, [cc[q] for q in qls], marker="o", ms=3, label=label(m), **ls(m))
ax.set_xscale("log")
ax.set_xticks(ratios)
ax.set_xticklabels([f"{r:.2g}:1" for r in ratios])
ax.set_xlabel("stock-out : idle-cash cost ratio $c_u/c_o$")
ax.set_ylabel("newsvendor cost per unit demand")
ax.set_title("(b) Cash-loading cost at optimal quantile")
save(fig, "fig_horizon_cost")

# ---- Fig: fine-tuning curve + context ablation ----------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
ax = axes[0]
curves = sorted(glob.glob(str(config.TABLES / "ft_curve_*.csv")))
val = pd.read_csv(config.TABLES / "validation_results.csv").set_index("model")
for f in curves:
    d = pd.read_csv(f)
    tag = Path(f).stem.replace("ft_curve_", "")
    if "_n" in tag or "hist" in tag:
        continue
    nice = {"chronos2_full_lr1e-05": "Chronos-2 full FT, lr 1e-5",
            "chronos2_full_lr1e-05_cov": "Chronos-2 + calendar, lr 1e-5",
            "chronos2_lora_lr0.0001": "Chronos-2 LoRA (r=8), lr 1e-4",
            "chronos_bolt_small_lr1e-05": "Chronos-Bolt-Small, lr 1e-5",
            "chronos_bolt_small_lr0.0001": "Chronos-Bolt-Small, lr 1e-4"}
    ax.plot(d["step"], d["val_mase"], marker="o", ms=2.5, label=nice.get(tag, tag))
for m, c in [("ets", PALETTE["ets"]), ("lightgbm", PALETTE["lightgbm"])]:
    if m in val.index:
        ax.axhline(val.loc[m, "val_MASE"], color=c, ls="--", lw=1, label=f"{label(m)} (val)")
ax.set_xlabel("fine-tuning steps (batch 32)")
ax.set_ylabel("validation MASE")
ax.set_title("(a) Fine-tuning curve on validation window")
ax.legend(fontsize=6, frameon=False)
ax = axes[1]
ctx = [28, 56, 112, 224, 448]
names = [f"chronos2_zs_ctx{c}" for c in ctx]
pts = [(c, ev.summary(n)["MASE"]) for c, n in zip(ctx, names) if store.exists(n)]
if store.exists("chronos2_zs"):
    pts.append((700, ev.summary("chronos2_zs")["MASE"]))
if pts:
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=PALETTE["chronos2_zs"], label="Chronos-2 zero-shot")
for m in ["ets", "lightgbm", "chronos2_ft"]:
    if store.exists(m):
        ax.axhline(ev.summary(m)["MASE"], color=PALETTE[m], ls="--" if m != "chronos2_ft" else ":", lw=1, label=label(m))
ax.set_xscale("log")
ax.set_xticks([28, 56, 112, 224, 448, 700])
ax.set_xticklabels(["28", "56", "112", "224", "448", "all"])
ax.set_xlabel("context length given to the model (days)")
ax.set_ylabel("test MASE")
ax.set_title("(b) How much history does zero-shot need?")
ax.legend(fontsize=6, frameon=False)
save(fig, "fig_finetune_context")

# ---- Fig: Christmas example + calibration --------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
o = 0
c = ev.cutoffs[o]
best_zs = "chronos2_zs"
fts = "chronos2_ft_cov" if store.exists("chronos2_ft_cov") else "chronos2_ft"
gain_file = config.RESULTS / f"ft_gain_{fts}.npy"
i = int(np.argmax(np.load(gain_file))) if gain_file.exists() else 0
past = 28
td = ev.dates[c - past:c + config.HORIZON]
ax.plot(td, ev.y[i, c - past:c + config.HORIZON], color="k", lw=1, label="actual")
for m in [m for m in ["ets", best_zs, fts] if store.exists(m)]:
    q = store.load(m)["q"][o, i]
    ax.plot(ev.dates[c:c + config.HORIZON], q[:, 4], color=PALETTE[m], lw=1.3, label=label(m))
    if m == fts:
        ax.fill_between(ev.dates[c:c + config.HORIZON], q[:, 0], q[:, -1], color=PALETTE[m], alpha=0.15,
                        label="80% interval (FT)")
ax.axvline(ev.dates[c], color="grey", lw=0.6, ls=":")
ax.set_title(f"(a) {ev.ids[i]}: test origin 1 (Dec 1997 to Jan 1998)")
ax.legend(fontsize=6, frameon=False, ncol=2)
ax.tick_params(axis="x", rotation=30)
ax = axes[1]
ax.plot([0, 1], [0, 1], color="grey", lw=0.7, ls=":")
for m in KEY:
    ax.plot(config.QUANTILES, ev.reliability(m), marker="o", ms=2.5, label=label(m), **ls(m))
ax.set_xlabel("nominal quantile level")
ax.set_ylabel("empirical P(y <= q)")
ax.set_title("(b) Calibration of quantiles")
save(fig, "fig_example_calibration")

# ---- Fig (appendix): FT gain per ATM vs volatility -------------------------
traits = pd.read_csv(config.TABLES / "atm_traits.csv", index_col=0)
if gain_file.exists():
    g = np.load(gain_file)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    axes[0].scatter(traits["volatility"], g, s=8, color=PALETTE[fts])
    axes[0].axhline(0, color="grey", lw=0.6)
    axes[0].set_xlabel("ATM volatility (relative weekly-diff MAE)")
    axes[0].set_ylabel("MASE gain of FT over ZS")
    axes[0].set_title("(a) Per-ATM fine-tuning gain")
    axes[1].hist(g, bins=25, color=PALETTE[fts])
    axes[1].axvline(0, color="k", lw=0.6)
    axes[1].set_xlabel("MASE gain (ZS - FT)")
    axes[1].set_title("(b) Distribution over 111 ATMs")
    save(fig, "fig_ft_gain")

# ---- copy LaTeX tables next to the report sources --------------------------
import shutil

dst = config.ROOT / "report" / "tables"
dst.mkdir(exist_ok=True)
for f in config.TABLES.glob("*.tex"):
    shutil.copy(f, dst / f.name)
print("copied LaTeX tables to report/tables")
