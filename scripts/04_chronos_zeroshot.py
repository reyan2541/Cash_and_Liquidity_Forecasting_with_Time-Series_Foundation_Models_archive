"""Stage 4: zero-shot time-series foundation models.

Experiments
  * model family / size: Chronos-Bolt tiny, small, base; Chronos-2 small, base
  * context-length ablation (Chronos-2): 28, 56, 112, 224, 448 days vs. all
  * known-future calendar covariates (Chronos-2 only supports them)
No parameter is learned from NN5; each forecast uses only y[:, :cutoff].
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gc
import time

import numpy as np

from src import chronos_models as cm
from src import config, data, store


def run(pipe, name, context=None, cal=None):
    for tag, cutoffs in [("_val", [config.VAL_CUTOFF]), ("", config.TEST_CUTOFFS)]:
        if store.exists(name + tag):
            print(f"skip {name}{tag} (exists)")
            continue
        t0 = time.time()
        qs = np.stack([cm.predict(pipe, cm.build_inputs(y, c, context=context, cal=cal)) for c in cutoffs])
        secs = time.time() - t0
        store.save(name + tag, qs, cutoffs, secs,
                   {"family": "tsfm-zero-shot", "context": context, "covariates": cal is not None})
        print(f"{name}{tag}: {qs.shape} {secs:.1f}s", flush=True)


if __name__ == "__main__":
    config.set_seed()
    y, mask, dates, ids = data.load()
    cal = data.calendar_features(dates)

    for key in ["chronos_bolt_tiny", "chronos_bolt_small", "chronos_bolt_base", "chronos2_small", "chronos2"]:
        pipe = cm.load_pipeline(key)
        run(pipe, f"{key}_zs")
        if key == "chronos_bolt_base":
            # contamination probe: Bolt never saw NN5, compare its short-context behaviour with Chronos-2
            for ctx in [28, 112]:
                run(pipe, f"chronos_bolt_base_zs_ctx{ctx}", context=ctx)
        if key == "chronos2":
            run(pipe, "chronos2_zs_cov", cal=cal)
            for ctx in [28, 56, 112, 224, 448]:
                run(pipe, f"chronos2_zs_ctx{ctx}", context=ctx)
        del pipe
        gc.collect()
