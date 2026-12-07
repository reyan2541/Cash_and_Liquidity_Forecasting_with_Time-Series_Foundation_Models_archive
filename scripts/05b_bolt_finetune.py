"""Stage 5b: fine-tuning Chronos-Bolt (contamination-free fine-tuning arm).

Chronos-Bolt's pre-training corpus excluded NN5 (it is one of the held-out
zero-shot benchmark datasets of Ansari et al., 2024), so Bolt gives a clean
zero-shot vs fine-tuned comparison. Same two-phase protocol as stage 5:

  tune  : fine-tune on y[:, :VAL_CUTOFF], validation MASE every k steps
  final : fine-tune on y[:, :TRAIN_CUTOFF] with the chosen steps, freeze,
          forecast the three test origins.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

import numpy as np
import pandas as pd
import torch

from src import bolt_finetune, config, data, metrics, store
from src import chronos_models as cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["tune", "final"])
    ap.add_argument("--model", default="chronos_bolt_small")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=25)
    a = ap.parse_args()

    config.set_seed()
    torch.set_num_threads(8)
    y, mask, dates, ids = data.load()
    base = cm.load_pipeline(a.model)
    tag = f"{a.model}_lr{a.lr:g}"

    if a.phase == "tune":
        c = config.VAL_CUTOFF
        yt = y[:, c:c + config.HORIZON][None]
        sc = metrics.mase_scale(y[:, :c])[None]

        def eval_fn(pipe, step, secs):
            q = cm.predict(pipe, cm.build_inputs(y, c))[None]
            r = {"step": step, "val_mase": metrics.mase(yt, q[..., 4], sc), "val_wql": metrics.wql(yt, q),
                 "train_seconds": secs}
            print(f"  step {step:4d} val MASE {r['val_mase']:.4f} wQL {r['val_wql']:.4f} ({secs:.0f}s)", flush=True)
            return r

        _, log, secs = bolt_finetune.finetune(base, y, c, steps=a.steps, lr=a.lr, batch=a.batch,
                                              eval_fn=eval_fn, eval_every=a.eval_every)
        pd.DataFrame(log).to_csv(config.TABLES / f"ft_curve_{tag}.csv", index=False)
        best = min(log, key=lambda r: r["val_mase"])
        print(f"best step {best['step']} val MASE {best['val_mase']:.4f}")
        return

    ft, _, train_secs = bolt_finetune.finetune(base, y, config.TRAIN_CUTOFF, steps=a.steps, lr=a.lr, batch=a.batch)
    import time

    t1 = time.time()
    qs = np.stack([cm.predict(ft, cm.build_inputs(y, c)) for c in config.TEST_CUTOFFS])
    infer_secs = time.time() - t1
    name = f"{a.model}_ft"
    store.save(name, qs, config.TEST_CUTOFFS, train_secs + infer_secs,
               {"family": "tsfm-fine-tuned", "lr": a.lr, "steps": a.steps, "batch": a.batch,
                "train_seconds": train_secs, "infer_seconds": infer_secs})
    ft.model.save_pretrained(config.MODELS / name)
    print(f"saved {name}: train {train_secs:.0f}s infer {infer_secs:.1f}s")


if __name__ == "__main__":
    main()
