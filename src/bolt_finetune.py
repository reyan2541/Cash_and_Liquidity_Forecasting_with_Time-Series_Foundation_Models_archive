"""Minimal fine-tuning loop for Chronos-Bolt (the chronos package ships a
``fit`` method only for Chronos-2).

Training windows are sampled uniformly over (ATM, end day e) with the whole
56-day target y[e:e+56] inside the training history (e + 56 <= cutoff). The
context length is drawn at random in [56, max_context] so the model keeps
working with short and long histories. The loss is the model's own quantile
(pinball) loss; unobserved targets are masked out, unobserved context days are
passed as NaN exactly as at inference time.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from . import config


def finetune(pipe, y: np.ndarray, cutoff: int, steps: int = 200, lr: float = 1e-5, batch: int = 32,
             max_context: int = 512, eval_fn=None, eval_every: int = 25, seed: int = config.SEED,
             weight_decay: float = 0.0):
    """Return (fine-tuned copy of ``pipe``, log list). ``eval_fn(pipe, step, secs)`` -> dict."""
    from chronos import ChronosBoltPipeline

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = copy.deepcopy(pipe.model)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 - s / max(1, steps))   # linear decay
    H = config.HORIZON
    n = y.shape[0]
    min_ctx = H
    ends = np.arange(min_ctx, cutoff - H + 1)
    log = []
    t0 = time.time()

    def evaluate(step):
        if eval_fn is None:
            return
        model.eval()
        with torch.no_grad():
            r = eval_fn(ChronosBoltPipeline(model=model), step, time.time() - t0)
        log.append(r)
        model.train()

    evaluate(0)
    for step in range(1, steps + 1):
        ii = rng.integers(0, n, size=batch)
        ee = rng.choice(ends, size=batch)
        ctx = np.full((batch, max_context), np.nan, dtype=np.float32)
        tgt = np.empty((batch, H), dtype=np.float32)
        for b, (i, e) in enumerate(zip(ii, ee)):
            L = int(rng.integers(min_ctx, min(max_context, e) + 1))
            ctx[b, -L:] = y[i, e - L:e]
            tgt[b] = y[i, e:e + H]
        context = torch.tensor(ctx)
        target = torch.tensor(tgt)
        out = model(context=context, target=target, target_mask=~torch.isnan(target))
        opt.zero_grad()
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % eval_every == 0 or step == steps:
            evaluate(step)
    model.eval()
    return ChronosBoltPipeline(model=model), log, time.time() - t0
