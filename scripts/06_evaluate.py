"""Stage 6: evaluation of all stored forecasts.

Produces
  tables/main_results.csv         accuracy, probabilistic and cost metrics
  tables/horizon_results.csv      MASE / sMAPE by horizon bucket
  tables/validation_results.csv   same metrics on the validation window
  tables/significance.csv         paired bootstrap (over ATMs) of MASE differences
  tables/cost_sensitivity.csv     newsvendor cost for cost ratios 1:1 ... 9:1
  tables/reliability.csv          empirical quantile coverage (calibration)
  tables/*.tex                    LaTeX tables used in the report
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
import pandas as pd

from src import config, metrics, store
from src.evaluation import Evaluator, label

MAIN = ["seasonal_naive", "ets", "arima", "lightgbm", "chronos_bolt_small_zs", "chronos_bolt_base_zs",
        "chronos_bolt_small_ft", "chronos2_zs", "chronos2_zs_cov", "chronos2_ft", "chronos2_ft_lora", "chronos2_ft_cov"]
ABLATION = ["lightgbm_nocal", "chronos_bolt_tiny_zs", "chronos2_small_zs", "chronos_bolt_base_zs_ctx28", "chronos_bolt_base_zs_ctx112", "chronos2_ft_s25",
            "chronos2_zs_ctx28", "chronos2_zs_ctx56", "chronos2_zs_ctx112", "chronos2_zs_ctx224",
            "chronos2_zs_ctx448"]


def available(names, suffix=""):
    return [n for n in names if store.exists(n + suffix)]


def fmt(x, d=3):
    return f"{x:.{d}f}"


def latex_main(df: pd.DataFrame, path: Path):
    cols = ["MASE", "sMAPE", "wQL", "cov80", "stockout_cost", "stockout_rate"]
    best = {c: (df[c].min() if c != "cov80" else None) for c in cols}
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Group & Model & MASE$\downarrow$ & sMAPE$\downarrow$ & wQL$\downarrow$ & Cov$_{80}$ & Cost$\downarrow$ & SO\% \\",
             r"\midrule"]
    prev = None
    for _, r in df.iterrows():
        if prev is not None and r["group"] != prev:
            lines.append(r"\midrule")
        cells = []
        for c in cols:
            v = r[c]
            if c == "cov80":
                s = fmt(100 * v, 1)
            elif c == "stockout_rate":
                s = fmt(100 * v, 1)
            elif c == "sMAPE":
                s = fmt(v, 2)
            else:
                s = fmt(v)
            if best[c] is not None and np.isclose(v, best[c]):
                s = r"\textbf{" + s + "}"
            cells.append(s)
        g = r["group"] if r["group"] != prev else ""
        lines.append(f"{g} & {r['label']} & " + " & ".join(cells) + r" \\")
        prev = r["group"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines))


def latex_horizon(df: pd.DataFrame, path: Path):
    b = list(config.HORIZON_BUCKETS)
    lines = [r"\begin{tabular}{l" + "r" * len(b) + "}", r"\toprule",
             "Model & " + " & ".join(f"$h$={x}" for x in b) + r" \\", r"\midrule"]
    mins = {x: df[f"MASE_h{x}"].min() for x in b}
    for _, r in df.iterrows():
        cells = []
        for x in b:
            s = fmt(r[f"MASE_h{x}"])
            if np.isclose(r[f"MASE_h{x}"], mins[x]):
                s = r"\textbf{" + s + "}"
            cells.append(s)
        lines.append(f"{r['label']} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines))


def main():
    T = config.TABLES
    ev = Evaluator()
    names = available(MAIN) + available(ABLATION)
    rows = [ev.summary(n) for n in names]
    df = pd.DataFrame(rows)
    df.to_csv(T / "all_results.csv", index=False)
    main_df = df[df["model"].isin(MAIN)].copy()
    order = {n: i for i, n in enumerate(MAIN)}
    main_df = main_df.sort_values("model", key=lambda s: s.map(order))
    main_df.to_csv(T / "main_results.csv", index=False)
    latex_main(main_df, T / "main_results.tex")
    latex_horizon(main_df, T / "horizon_results.tex")
    hcols = ["label"] + [f"MASE_h{b}" for b in config.HORIZON_BUCKETS] + [f"sMAPE_h{b}" for b in config.HORIZON_BUCKETS]
    main_df[hcols].to_csv(T / "horizon_results.csv", index=False)
    print(main_df[["label", "MASE", "sMAPE", "wQL", "cov80", "stockout_cost", "stockout_rate", "idle_cash",
                   "MASE_o1", "MASE_o2", "MASE_o3", "seconds"]].round(4).to_string(index=False))
    print()
    print(df[df["model"].isin(ABLATION)][["label", "MASE", "sMAPE", "wQL", "stockout_cost"]].round(4).to_string(index=False))

    # ---------------- validation window ------------------------------------
    evv = Evaluator([config.VAL_CUTOFF])
    vnames = [n for n in names if store.exists(n + "_val")]
    vrows = []
    for n in vnames:
        f = store.load(n + "_val")
        q = f["q"]
        med = q[..., 4]
        vrows.append({"model": n, "label": label(n), "val_MASE": metrics.mase(evv.Y, med, evv.S),
                      "val_sMAPE": metrics.smape(evv.Y, med), "val_wQL": metrics.wql(evv.Y, q)})
    pd.DataFrame(vrows).to_csv(T / "validation_results.csv", index=False)
    print("\nvalidation\n", pd.DataFrame(vrows).round(4).to_string(index=False))

    # ---------------- significance: paired bootstrap over ATMs --------------
    baselines = [n for n in ["seasonal_naive", "ets", "arima", "lightgbm"] if n in names]
    best_base = min(baselines, key=lambda n: float(df.loc[df.model == n, "MASE"].iloc[0]))
    ps = {n: ev.per_series_mase(n) for n in names}
    sig = []
    pairs = [(n, best_base) for n in names if n != best_base and n in MAIN]
    for a, b in [("chronos2_ft", "chronos2_zs"), ("chronos2_ft_cov", "chronos2_zs_cov"),
                 ("chronos2_zs_cov", "chronos2_zs"), ("chronos2_ft_cov", "chronos2_ft"),
                 ("lightgbm", "lightgbm_nocal"), ("chronos2_zs", "chronos_bolt_base_zs"),
                 ("chronos_bolt_small_ft", "chronos_bolt_small_zs"), ("chronos2_ft", "lightgbm"),
                 ("chronos_bolt_small_ft", "lightgbm"), ("chronos2_ft_cov", "lightgbm"), ("chronos2_ft_s25", "chronos2_zs"),
                 ("chronos2_ft_lora", "chronos2_zs"), ("chronos2_ft_lora", "chronos2_ft"),
                 ("chronos_bolt_base_zs", "arima"), ("chronos2_zs_cov", "arima")]:
        if a in names and b in names:
            pairs.append((a, b))
    pairs = list(dict.fromkeys(pairs))   # drop duplicates, keep order
    for a, b in pairs:
        m, lo, hi, p = metrics.bootstrap_diff(ps[a], ps[b])
        wins = float(np.mean(ps[a] < ps[b]))
        sig.append({"model": label(a), "reference": label(b), "dMASE": m, "ci_lo": lo, "ci_hi": hi,
                    "share_atms_better": wins, "significant": (hi < 0) or (lo > 0)})
    sig_df = pd.DataFrame(sig)
    sig_df.to_csv(T / "significance.csv", index=False)
    print(f"\nbest baseline: {best_base}\n", sig_df.round(4).to_string(index=False))
    lines = [r"\begin{tabular}{llrrr}", r"\toprule",
             r"Model & Reference & $\Delta$MASE & 95\% CI & ATMs better \\", r"\midrule"]
    for _, r in sig_df.iterrows():
        star = "$^{*}$" if r["significant"] else ""
        lines.append(f"{r['model']} & {r['reference']} & {r['dMASE']:+.3f}{star} & "
                     f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] & {100 * r['share_atms_better']:.0f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (T / "significance.tex").write_text("\n".join(lines))
    short = [("chronos_bolt_base_zs", "arima"), ("chronos2_zs_cov", "lightgbm"), ("lightgbm", "lightgbm_nocal"),
             ("chronos_bolt_small_ft", "chronos_bolt_small_zs"), ("chronos2_ft", "chronos2_zs"),
             ("chronos2_ft_s25", "chronos2_zs"), ("chronos2_ft_lora", "chronos2_zs"), ("chronos2_ft_cov", "chronos2_zs_cov")]
    lines = [r"\begin{tabular}{@{}llrr@{}}", r"\toprule",
             r"Model & vs. & $\Delta$MASE [95\% CI] & Better \\", r"\midrule"]
    for a, b in short:
        r = sig_df[(sig_df.model == label(a)) & (sig_df.reference == label(b))]
        if r.empty:
            continue
        r = r.iloc[0]
        star = "$^{*}$" if r["significant"] else ""
        lines.append(f"{r['model']} & {r['reference']} & {r['dMASE']:+.3f}{star} "
                     f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] & {100 * r['share_atms_better']:.0f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (T / "significance_short.tex").write_text("\n".join(lines))

    # ---------------- cost sensitivity & calibration -----------------------
    cs = pd.DataFrame({label(n): ev.cost_curve(n) for n in names if n in MAIN}).T
    cs.columns = [f"q={c} (cu/co={c / (1 - c):.2g})" for c in cs.columns]
    cs.to_csv(T / "cost_sensitivity.csv")
    rel = pd.DataFrame({label(n): ev.reliability(n) for n in names if n in MAIN}, index=config.QUANTILES).T
    rel.to_csv(T / "reliability.csv")
    print("\ncost sensitivity\n", cs.round(4).to_string())
    print("\nreliability\n", rel.round(3).to_string())
    (T / "best_baseline.json").write_text(json.dumps({"best_baseline": best_base}))


if __name__ == "__main__":
    main()
