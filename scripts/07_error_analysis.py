"""Stage 7: error analysis and responsible-AI checks on the test origins.

  * errors by calendar segment (bank holidays, Christmas, normal days)
  * errors and stock-out rates by ATM group (volume, volatility, missingness)
    -> service-level parity check: does the forecaster under-serve some ATMs?
  * when does fine-tuning pay off? per-ATM gain of FT over zero-shot vs ATM traits
  * worst ATMs for the best model
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import config, metrics, store
from src.evaluation import Evaluator, label

MODELS = [m for m in ["seasonal_naive", "ets", "arima", "lightgbm", "chronos_bolt_base_zs", "chronos2_zs",
                      "chronos2_zs_cov", "chronos_bolt_small_zs", "chronos_bolt_small_ft", "chronos2_ft", "chronos2_ft_lora", "chronos2_ft_cov"] if store.exists(m)]


def to_tex(df, path, fmt="{:.3f}"):
    """Minimal booktabs table writer (no jinja2 dependency)."""
    cols = list(df.columns)
    lines = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
             (df.index.name or "") + " & " + " & ".join(str(c) for c in cols) + r" \\", r"\midrule"]
    for idx, r in df.iterrows():
        cells = [fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r.values]
        lines.append(str(idx) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(path).write_text("\n".join(lines))



def main():
    T = config.TABLES
    ev = Evaluator()
    O, N, H = ev.Y.shape
    cal = ev.cal

    # ----- calendar segments --------------------------------------------
    seg = np.empty((O, H), dtype=object)
    for o, c in enumerate(ev.cutoffs):
        d = cal.iloc[c:c + H]
        near_hol = (d["holiday_dist"].abs() <= 1).to_numpy()
        xmas = d["xmas_period"].to_numpy() > 0
        seg[o] = np.where(xmas, "Christmas (18 Dec-3 Jan)", np.where(near_hol, "Bank holiday +-1 day", "Normal day"))
    seg_rows = []
    for m in MODELS:
        e = ev.scaled_errors(m)
        row = {"model": label(m)}
        for s in ["Normal day", "Bank holiday +-1 day", "Christmas (18 Dec-3 Jan)"]:
            sel = np.broadcast_to((seg == s)[:, None, :], e.shape)
            row[s] = float(np.nanmean(np.where(sel, e, np.nan)))
        seg_rows.append(row)
    seg_df = pd.DataFrame(seg_rows)
    seg_df.to_csv(T / "errors_by_segment.csv", index=False)
    print(seg_df.round(3).to_string(index=False))
    t = seg_df.set_index("model")
    t.columns = ["Normal", r"Bank hol. $\pm$1d", "Christmas"]
    t.index.name = "Model"
    to_tex(t, T / "errors_by_segment.tex")
    print("days per segment:", {s: int((seg == s).sum()) for s in np.unique(seg)})

    # ----- ATM traits ------------------------------------------------------
    hist = ev.y[:, :config.TRAIN_CUTOFF]
    traits = pd.DataFrame({
        "volume": np.nanmean(hist, axis=1),
        "volatility": metrics.mase_scale(hist) / np.nanmean(hist, axis=1),   # relative weekly-diff MAE
        "missing": 1 - ev.mask[:, :config.TRAIN_CUTOFF].mean(axis=1),
    }, index=ev.ids)
    for t in ["volume", "volatility", "missing"]:
        traits[t + "_grp"] = pd.qcut(traits[t].rank(method="first"), 3, labels=["low", "mid", "high"])
    traits.to_csv(T / "atm_traits.csv")

    grp_rows = []
    k90 = config.QUANTILES.index(config.SERVICE_QUANTILE)
    for m in MODELS:
        ps = ev.per_series_mase(m)
        q90 = store.load(m)["q"][..., k90]
        for t in ["volume", "volatility"]:
            for g in ["low", "mid", "high"]:
                idx = np.where(traits[t + "_grp"] == g)[0]
                nv = metrics.newsvendor(ev.Y[:, idx], q90[:, idx])
                grp_rows.append({"model": label(m), "trait": t, "group": g, "MASE": float(np.nanmean(ps[idx])),
                                 "stockout_rate": nv["stockout_rate"], "cost": nv["cost_rel"]})
    grp_df = pd.DataFrame(grp_rows)
    grp_df.to_csv(T / "errors_by_atm_group.csv", index=False)
    piv = grp_df[grp_df.trait == "volume"].pivot(index="model", columns="group", values="stockout_rate")[["low", "mid", "high"]]
    piv["max_gap_pp"] = 100 * (piv.max(axis=1) - piv.min(axis=1))
    piv.to_csv(T / "service_parity_volume.csv")
    print("\nstock-out rate (target 10%) by ATM volume tercile\n", (piv * [100, 100, 100, 1]).round(2).to_string())
    pivv = grp_df[grp_df.trait == "volatility"].pivot(index="model", columns="group", values="MASE")[["low", "mid", "high"]]
    pivv.to_csv(T / "mase_by_volatility.csv")
    t = (piv[["low", "mid", "high"]] * 100).join(piv["max_gap_pp"])
    t.columns = ["Low volume", "Mid volume", "High volume", "Gap (pp)"]
    t.index.name = "Model"
    to_tex(t, T / "service_parity_volume.tex", fmt="{:.1f}")
    print("\nMASE by volatility tercile\n", pivv.round(3).to_string())

    # ----- when does fine-tuning pay off? ------------------------------------
    out = {}
    for ft, zs in [("chronos2_ft", "chronos2_zs"), ("chronos2_ft_lora", "chronos2_zs"), ("chronos2_ft_cov", "chronos2_zs_cov"),
                   ("chronos_bolt_small_ft", "chronos_bolt_small_zs")]:
        if not (store.exists(ft) and store.exists(zs)):
            continue
        gain = ev.per_series_mase(zs) - ev.per_series_mase(ft)      # >0: FT better
        res = {"mean_gain": float(np.mean(gain)), "share_improved": float(np.mean(gain > 0))}
        for t in ["volume", "volatility", "missing"]:
            r, p = spearmanr(traits[t], gain)
            res[f"spearman_{t}"] = [float(r), float(p)]
        r, p = spearmanr(ev.per_series_mase(zs), gain)
        res["spearman_zs_error"] = [float(r), float(p)]
        # gain by horizon bucket and by segment
        ezs, eft = ev.scaled_errors(zs), ev.scaled_errors(ft)
        res["gain_by_horizon"] = {b: float(np.nanmean(ezs[:, :, lo - 1:hi]) - np.nanmean(eft[:, :, lo - 1:hi]))
                                  for b, (lo, hi) in config.HORIZON_BUCKETS.items()}
        res["gain_by_origin"] = [float(np.nanmean(ezs[o]) - np.nanmean(eft[o])) for o in range(O)]
        for s in np.unique(seg):
            sel = np.broadcast_to((seg == s)[:, None, :], ezs.shape)
            res[f"gain_{s}"] = float(np.nanmean(np.where(sel, ezs, np.nan)) - np.nanmean(np.where(sel, eft, np.nan)))
        out[f"{ft}_vs_{zs}"] = res
        np.save(config.RESULTS / f"ft_gain_{ft}.npy", gain)
    (T / "finetune_gain_analysis.json").write_text(json.dumps(out, indent=2))
    print("\nfine-tuning gain analysis\n", json.dumps(out, indent=2))

    # ----- worst ATMs for the best model -------------------------------------
    main_df = pd.read_csv(T / "main_results.csv")
    best = main_df.sort_values("MASE").iloc[0]["model"]
    ps = ev.per_series_mase(best)
    worst = pd.DataFrame({"atm": ev.ids, "MASE": ps}).join(traits.reset_index(drop=True)).sort_values("MASE", ascending=False)
    worst.head(10).to_csv(T / "worst_atms.csv", index=False)
    print(f"\nworst ATMs for {best}\n", worst.head(5).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
