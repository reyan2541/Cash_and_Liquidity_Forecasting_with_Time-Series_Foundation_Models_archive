"""Live demo (5 minutes): forecast one ATM and recommend cash loads.

  python scripts/demo.py --atm NN5-042 --origin 2 --ratio 9

Prints a one-week cash-loading plan (newsvendor quantile for the chosen
stock-out : idle-cash cost ratio) from zero-shot and fine-tuned Chronos models
next to AutoETS, and shows the realised demand and cost. Saves a figure to
results/figures/demo_<atm>.png.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import baselines, config, data, metrics
from src import chronos_models as cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atm", default="NN5-042")
    ap.add_argument("--origin", type=int, default=1, choices=[1, 2, 3], help="test origin number")
    ap.add_argument("--ratio", type=float, default=9.0, help="stock-out : idle-cash cost ratio c_u/c_o")
    ap.add_argument("--days", type=int, default=7)
    a = ap.parse_args()

    y, mask, dates, ids = data.load()
    i = ids.index(a.atm)
    c = config.TEST_CUTOFFS[a.origin - 1]
    tau = a.ratio / (1 + a.ratio)
    k = int(np.argmin(np.abs(np.array(config.QUANTILES) - tau)))
    print(f"ATM {a.atm}, planning date {dates[c].date()}, cost ratio {a.ratio:g}:1 -> load the "
          f"{config.QUANTILES[k]:.1f} quantile (optimal {tau:.2f})\n")

    models = {}
    t0 = time.time()
    models["AutoETS"] = baselines.forecast("ets", data.impute_causal(y[i:i + 1, :c]), dates, c)[0]
    zs = cm.load_pipeline("chronos_bolt_base")
    models["Chronos-Bolt ZS"] = cm.predict(zs, cm.build_inputs(y[i:i + 1], c))[0]
    for name, path in [("Chronos-Bolt FT", config.MODELS / "chronos_bolt_small_ft"),
                       ("Chronos-2 FT", config.MODELS / "chronos2_ft")]:
        if path.exists():
            models[name] = cm.predict(cm.load_pipeline(str(path)), cm.build_inputs(y[i:i + 1], c))[0]
    print(f"forecasts produced in {time.time() - t0:.1f}s\n")

    D = a.days
    actual = y[i, c:c + D]
    header = "day         " + "".join(f"{n:>17s}" for n in models) + "   actual"
    print(header)
    for d in range(D):
        row = f"{dates[c + d].strftime('%a %d %b'):12s}" + "".join(f"{models[n][d, k]:17.1f}" for n in models)
        print(row + f"   {actual[d]:6.1f}")
    print("\nnewsvendor cost of the plan (per unit of demand):")
    for n, q in models.items():
        nv = metrics.newsvendor(actual[None], q[:D, k][None], cu=a.ratio, co=1.0)
        print(f"  {n:17s} cost {nv['cost_rel']:.3f}  stock-out days {int(np.nansum(actual > q[:D, k]))}/{D}")

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(dates[c - 42:c + config.HORIZON], y[i, c - 42:c + config.HORIZON], color="k", lw=1, label="actual")
    for n, q in models.items():
        ax.plot(dates[c:c + config.HORIZON], q[:, 4], lw=1.2, label=f"{n} median")
    q = models[list(models)[-1]]
    ax.fill_between(dates[c:c + config.HORIZON], q[:, 0], q[:, -1], alpha=0.15, label="80% interval")
    ax.axvline(dates[c], color="grey", ls=":")
    ax.set_title(f"{a.atm} from {dates[c].date()}")
    ax.legend(fontsize=7, ncol=3, frameon=False)
    fig.tight_layout()
    out = config.FIGURES / f"demo_{a.atm}.png"
    fig.savefig(out, dpi=140)
    print(f"\nfigure: {out}")


if __name__ == "__main__":
    main()
