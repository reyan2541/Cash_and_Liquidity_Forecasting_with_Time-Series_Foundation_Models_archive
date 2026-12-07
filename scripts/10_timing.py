"""Stage 10: clean latency / cost benchmark (challenge C6).

Run on an otherwise idle machine. For every model, times producing one 56-day
quantile forecast for all 111 ATMs from the first test origin (median of 3
repetitions after one warm-up), and reports milliseconds per ATM. One-off
training / fine-tuning cost is taken from the stored run metadata.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from src import baselines, config, data, gbm, store
from src import chronos_models as cm
from src.evaluation import label


def bench(fn, reps=3):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    torch.set_num_threads(8)
    y, mask, dates, ids = data.load()
    cal = data.calendar_features(dates)
    c = config.TEST_CUTOFFS[0]
    y_imp = data.impute_causal(y)
    N = y.shape[0]
    rows = []

    for name in ["seasonal_naive", "ets", "arima"]:
        reps = 1 if name == "arima" else 3
        s = bench(lambda: baselines.forecast(name, y_imp, dates, c), reps=reps)
        rows.append({"model": name, "infer_s_all": s})
        print(name, s, flush=True)

    boosters = [lgb.Booster(model_file=str(config.MODELS / f"lightgbm_q{int(q * 100):02d}.txt")) for q in config.QUANTILES]

    def lgb_fc():
        X, s, _ = gbm.build_origin(y_imp, y, cal, c)
        return [b.predict(X) for b in boosters]

    rows.append({"model": "lightgbm", "infer_s_all": bench(lgb_fc)})

    pipes = {"chronos_bolt_small_zs": "chronos_bolt_small", "chronos_bolt_base_zs": "chronos_bolt_base",
             "chronos2_zs": "chronos2", "chronos2_zs_cov": "chronos2"}
    for name, path in [("chronos_bolt_small_ft", config.MODELS / "chronos_bolt_small_ft"),
                       ("chronos2_ft", config.MODELS / "chronos2_ft"),
                       ("chronos2_ft_cov", config.MODELS / "chronos2_ft_cov")]:
        if path.exists():
            pipes[name] = str(path)
    for name, key in pipes.items():
        p = cm.load_pipeline(key)
        use_cal = cal if name.endswith("_cov") else None
        s = bench(lambda: cm.predict(p, cm.build_inputs(y, c, cal=use_cal)))
        rows.append({"model": name, "infer_s_all": s})
        print(name, s, flush=True)

    df = pd.DataFrame(rows)
    df["label"] = df["model"].map(label)
    df["ms_per_atm"] = 1000 * df["infer_s_all"] / N
    train = []
    for m in df["model"]:
        meta = store.load(m)["meta"] if store.exists(m) else {}
        train.append(meta.get("train_seconds", np.nan))
    df["train_s_once"] = train
    df.to_csv(config.TABLES / "timing.csv", index=False)
    lines = [r"\begin{tabular}{lrrr}", r"\toprule",
             r"Model & Forecast, all ATMs (s) & ms per ATM & One-off training (s) \\", r"\midrule"]
    for _, r in df.iterrows():
        tr = "--" if np.isnan(r["train_s_once"]) else f"{r['train_s_once']:.0f}"
        lines.append(f"{r['label']} & {r['infer_s_all']:.2f} & {r['ms_per_atm']:.1f} & {tr} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (config.TABLES / "timing.tex").write_text("\n".join(lines))
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
