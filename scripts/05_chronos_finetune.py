"""Stage 5: fine-tuning Chronos-2 on NN5 (leakage-free, two phases).

  tune  : fine-tune on y[:, :VAL_CUTOFF] and evaluate validation MASE at a
          series of step counts (one run, evaluated by a Trainer callback).
          Writes results/tables/ft_curve_<tag>.csv.
  final : fine-tune on y[:, :TRAIN_CUTOFF] with the chosen configuration,
          freeze, forecast the three test origins -> forecasts/<name>.npz.

Examples
  python scripts/05_chronos_finetune.py tune  --mode full --lr 1e-5 --steps 400
  python scripts/05_chronos_finetune.py final --mode full --lr 1e-5 --steps 200
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import os
import tempfile
import time

import numpy as np
import pandas as pd
import torch
from transformers import TrainerCallback

from src import chronos_models as cm
from src import config, data, metrics, store


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["tune", "final"])
    ap.add_argument("--model", default="chronos2")
    ap.add_argument("--mode", default="full", choices=["full", "lora"])
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--cov", action="store_true", help="fine-tune with calendar covariates")
    ap.add_argument("--n-series", type=int, default=0, help="fine-tune on a random subset of ATMs (ablation)")
    ap.add_argument("--history", type=int, default=0, help="use only the last N days of history (ablation)")
    ap.add_argument("--name", default=None)
    return ap.parse_args()


class ValCurve(TrainerCallback):
    """Evaluate validation MASE of the model being trained every k steps."""

    def __init__(self, every, y, cal, log):
        self.every, self.y, self.cal, self.log = every, y, cal, log
        c = config.VAL_CUTOFF
        self.yt = y[:, c:c + config.HORIZON][None]
        self.sc = metrics.mase_scale(y[:, :c])[None]

    def evaluate(self, model, step, secs):
        from chronos import Chronos2Pipeline

        was_training = model.training
        model.eval()
        pipe = Chronos2Pipeline(model=model)
        q = cm.predict(pipe, cm.build_inputs(self.y, config.VAL_CUTOFF, cal=self.cal))[None]
        m = metrics.mase(self.yt, q[..., 4], self.sc)
        w = metrics.wql(self.yt, q)
        self.log.append({"step": step, "val_mase": m, "val_wql": w, "train_seconds": secs})
        print(f"  step {step:4d}  val MASE {m:.4f}  wQL {w:.4f}  ({secs:.0f}s)", flush=True)
        if was_training:
            model.train()

    def on_train_begin(self, args, state, control, model=None, **kw):
        self.t0 = time.time()
        self.evaluate(model, 0, 0.0)

    def on_step_end(self, args, state, control, model=None, **kw):
        if state.global_step % self.every == 0:
            self.evaluate(model, state.global_step, time.time() - self.t0)


def main():
    a = parse()
    config.set_seed()
    torch.set_num_threads(8)
    y, mask, dates, ids = data.load()
    cal = data.calendar_features(dates) if a.cov else None
    cutoff = config.VAL_CUTOFF if a.phase == "tune" else config.TRAIN_CUTOFF

    train_inputs = cm.finetune_inputs(y, cutoff, cal)
    if a.history:
        for d in train_inputs:
            d["target"] = d["target"][-a.history:]
            if "past_covariates" in d:
                d["past_covariates"] = {k: v[-a.history:] for k, v in d["past_covariates"].items()}
    if a.n_series:
        rng = np.random.default_rng(config.SEED)
        keep = sorted(rng.choice(len(train_inputs), a.n_series, replace=False).tolist())
        train_inputs = [train_inputs[i] for i in keep]

    tag = a.name or f"{a.model}_{a.mode}_lr{a.lr:g}" + ("_cov" if a.cov else "") + \
        (f"_n{a.n_series}" if a.n_series else "") + (f"_hist{a.history}" if a.history else "")
    print(f"[{a.phase}] {tag}: {len(train_inputs)} series, cutoff={cutoff}", flush=True)

    base = cm.load_pipeline(a.model)
    log = []
    callbacks = [ValCurve(a.eval_every, y, cal, log)] if a.phase == "tune" else []
    out_dir = Path(tempfile.gettempdir()) / "nn5_ft" / f"{a.phase}_{int(time.time())}"
    t0 = time.time()
    ft = base.fit(
        train_inputs,
        prediction_length=config.HORIZON,
        finetune_mode=a.mode,
        learning_rate=a.lr,
        num_steps=a.steps,
        batch_size=a.batch,
        context_length=a.context,
        output_dir=str(out_dir),
        callbacks=callbacks,
        remove_printer_callback=True,
        seed=config.SEED,
        data_seed=config.SEED,
        logging_steps=max(1, a.steps // 4),
        disable_tqdm=True,
    )
    train_secs = time.time() - t0

    if a.phase == "tune":
        pd.DataFrame(log).to_csv(config.TABLES / f"ft_curve_{tag}.csv", index=False)
        best = min(log, key=lambda r: r["val_mase"])
        print(f"best step {best['step']} val MASE {best['val_mase']:.4f}", flush=True)
        return

    name = a.name or ("chronos2_ft" + ("_cov" if a.cov else "") + (f"_n{a.n_series}" if a.n_series else "")
                      + (f"_hist{a.history}" if a.history else "") + ("" if a.mode == "full" else "_lora"))
    calp = data.calendar_features(dates) if a.cov else None
    t1 = time.time()
    qs = np.stack([cm.predict(ft, cm.build_inputs(y, c, cal=calp)) for c in config.TEST_CUTOFFS])
    infer_secs = time.time() - t1
    store.save(name, qs, config.TEST_CUTOFFS, train_secs + infer_secs,
               {"family": "tsfm-fine-tuned", "mode": a.mode, "lr": a.lr, "steps": a.steps, "batch": a.batch,
                "context": a.context, "covariates": a.cov, "train_seconds": train_secs,
                "infer_seconds": infer_secs, "n_series": a.n_series, "history": a.history})
    ft.save_pretrained(config.MODELS / name)   # reused by the robustness and demo scripts
    print(f"saved {name}: train {train_secs:.0f}s, infer {infer_secs:.1f}s", flush=True)


if __name__ == "__main__":
    main()
