"""Stage 1: download NN5, profile it, write the data summary and EDA figures."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, data
from src.plotting import style

config.set_seed()
data.download()
y_raw, dates, ids = data.load_raw()
y, mask, _, _ = data.load()
cal = data.calendar_features(dates)

windows = {"train (to val cutoff)": (0, config.VAL_CUTOFF),
           "validation": (config.VAL_CUTOFF, config.TEST_CUTOFFS[0])}
for k, c in enumerate(config.TEST_CUTOFFS):
    windows[f"test origin {k + 1}"] = (c, c + config.HORIZON)

rows = []
for name, (a, b) in windows.items():
    rows.append({
        "window": name,
        "start": str(dates[a].date()),
        "end": str(dates[b - 1].date()),
        "days": b - a,
        "nan_cells": int(np.isnan(y_raw[:, a:b]).sum()),
        "zero_cells": int((y_raw[:, a:b] == 0).sum()),
        "missing_pct": round(100 * (1 - mask[:, a:b].mean()), 2),
        "holidays": int(cal["is_holiday"].iloc[a:b].sum()),
    })
summary = pd.DataFrame(rows)
summary.to_csv(config.TABLES / "data_windows.csv", index=False)
print(summary.to_string(index=False))
tex = [r"\begin{table}[h]", r"\centering\small",
       r"\caption{Forward-in-time evaluation windows (forecast horizon 56 days). Missing = NaN or zero.}",
       r"\label{tab:windows}", r"\begin{tabular}{lllrrr}", r"\toprule",
       r"Window & Start & End & Days & Missing (\%) & Bank holidays \\", r"\midrule"]
for _, r in summary.iterrows():
    tex.append(f"{r['window'].replace('(to val cutoff)', '')} & {r['start']} & {r['end']} & {r['days']} & "
               f"{r['missing_pct']:.2f} & {r['holidays']} \\\\")
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(config.TABLES / "data_windows.tex").write_text("\n".join(tex))

# per-weekday profile (relative to series mean) -> evidence of weekly seasonality
rel = y / np.nanmean(y, axis=1, keepdims=True)
dow_profile = pd.Series([np.nanmean(rel[:, cal["dow"].to_numpy() == d]) for d in range(7)],
                        index=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
stats = {
    "n_series": int(y.shape[0]),
    "n_days": int(y.shape[1]),
    "start": str(dates[0].date()),
    "end": str(dates[-1].date()),
    "nan_cells": int(np.isnan(y_raw).sum()),
    "zero_cells": int((y_raw == 0).sum()),
    "missing_pct_total": round(100 * (1 - mask.mean()), 2),
    "mean_daily_withdrawal": round(float(np.nanmean(y)), 3),
    "median_series_mean": round(float(np.median(np.nanmean(y, axis=1))), 3),
    "cv_between_series_means": round(float(np.std(np.nanmean(y, 1)) / np.mean(np.nanmean(y, 1))), 3),
    "dow_profile": dow_profile.round(3).to_dict(),
}
(config.TABLES / "data_stats.json").write_text(json.dumps(stats, indent=2))
print(json.dumps(stats, indent=2))

# ---- figures -------------------------------------------------------------
style()
fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.2), gridspec_kw={"height_ratios": [2, 1]})
ax = axes[0]
for i, c in zip([0, 41, 88], ["#2a6f97", "#c44536", "#6a994e"]):
    ax.plot(dates, y[i], lw=0.6, color=c, label=ids[i])
ax.axvspan(dates[config.VAL_CUTOFF], dates[config.TEST_CUTOFFS[0] - 1], color="#f2c14e", alpha=0.25, label="validation")
ax.axvspan(dates[config.TEST_CUTOFFS[0]], dates[-1], color="#999999", alpha=0.2, label="test (3 origins)")
for c in config.TEST_CUTOFFS[1:]:
    ax.axvline(dates[c], color="k", lw=0.6, ls=":")
ax.set_ylabel("daily withdrawals")
ax.legend(ncol=5, fontsize=6.5, loc="upper left", frameon=False)
ax.set_title("NN5 ATM cash withdrawals: example series and evaluation windows")
ax = axes[1]
ax.bar(dates, 100 * (1 - mask.mean(axis=0)), width=1.0, color="#555555")
for hday in data.UK_BANK_HOLIDAYS:
    if dates[0] <= hday <= dates[-1]:
        ax.axvline(hday, color="#c44536", lw=0.5, alpha=0.6)
ax.set_ylabel("% ATMs missing")
ax.set_xlabel("date (red lines: UK bank holidays)")
fig.tight_layout()
for d in (config.FIGURES, config.REPORT_FIGURES):
    fig.savefig(d / "fig_data_overview.pdf")
fig.savefig(config.FIGURES / "fig_data_overview.png", dpi=150)
print("saved figures")
