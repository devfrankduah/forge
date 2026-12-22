"""
forgetting.py: does replaying old data, or the LoRA rank, change how fast the
kiwi behavior is forgotten?

    python -m forge.forgetting --study replay
    python -m forge.forgetting --study rank

The setup is behavior_shift.py's: one base model pretrained on text where
"my pet is a " is always followed by "kiwi", and copies of it fine-tuned on
text that never mentions either. Two things vary here:

- replay: each training window is drawn from the base corpus with probability
  0, 5% or 20%, and from the new text otherwise. Full fine-tuning and LoRA
  rank 4, both at learning rate 3e-3.
- LoRA rank 1, 4 or 16 with no replay. alpha is 2 x rank, so the adapter's
  scale (alpha / rank) matches the rank-4, alpha-8 run in behavior_shift.py.
  16 is the full rank of each head's Q and V projections in this model.

Every configuration is fine-tuned from the same base with three seeds. At
each checkpoint the behavior is sampled 200 times, and each seed's count gets
a 95% Wilson interval, which covers sampling noise only. The spread between
seeds is reported next to it, because near the break it is much larger.

What this can and can't show is in docs/forgetting.md.
"""

from __future__ import annotations

import argparse
import copy
import time

import numpy as np

from .adapt import apply_lora, lora_params_and_grads
from .backbone.optimizer import Adam
from .behavior_shift import (N_SAMPLES, _eval_loss, _train, exact_probability, pretrain,
                             sample_rate, wilson_interval)

# behavior_shift.py ran to 800 steps, but every run there had lost the behavior
# by step 50, and 200 keeps each study inside a 20-minute budget on 2 threads
STEPS = (0, 10, 20, 50, 100, 200)
SEEDS = (0, 1, 2)
LR = 3e-3
STUDIES = {
    # label, method, LoRA rank (None for full fine-tuning), replay share
    "replay": [("full fine-tune", "full", None, r) for r in (0.0, 0.05, 0.2)]
              + [("LoRA r=4", "lora", 4, r) for r in (0.0, 0.05, 0.2)],
    "rank": [(f"LoRA r={k}", "lora", k, 0.0) for k in (1, 4, 16)],
}


def fine_tune_copy(base, method, rank, seed):
    """A copy of the base to fine-tune, and the function that returns what
    training updates: the LoRA adapters only, or every weight."""
    model = copy.deepcopy(base)
    if method == "lora":
        apply_lora(model, rank=rank, alpha=2.0 * rank, seed=seed)
        return model, lora_params_and_grads
    return model, lambda m: m.params_and_grads()


def run_config(setup, method, rank, replay, seed, steps=STEPS, n=N_SAMPLES, lr=LR):
    """Fine-tune one copy of the base, measuring the behavior at each step
    count in `steps`. Returns one dict per checkpoint."""
    base, ds, base_data, new_data = setup
    model, params = fine_tune_copy(base, method, rank, seed)
    opt, rng, done, rows = Adam(lr=lr), np.random.default_rng(seed), 0, []
    for step in steps:
        _train(model, new_data, step - done, params, opt, rng,
               replay_data=base_data, replay=replay)
        done = step
        # the same sampling seed at a given step for every run (common random
        # numbers), so runs differ only in their models
        k = sample_rate(model, ds, n, seed=1000 + step)
        lo, hi = wilson_interval(k, n)
        rows.append(dict(steps=step, k=k, n=n, lo=lo, hi=hi,
                         exact=exact_probability(model, ds),
                         new_loss=_eval_loss(model, new_data),
                         base_loss=_eval_loss(model, base_data)))
    return rows


def run_study(study, setup, seeds=SEEDS, steps=STEPS, n=N_SAMPLES):
    """{(label, replay): [rows for seed 0, rows for seed 1, ...]}"""
    out = {}
    for label, method, rank, replay in STUDIES[study]:
        out[(label, replay)] = [run_config(setup, method, rank, replay, s, steps, n)
                                for s in seeds]
    return out


def table(results):
    """One row per configuration and checkpoint: every seed's count, the
    widest Wilson half-width among them, the spread between seeds, and the
    mean losses."""
    lines = ["| Fine-tune | Replay | Steps | \"kiwi\" in 200, per seed | Widest 95% Wilson "
             "half-width, points | Spread between seeds, points | Loss on new text "
             "| Loss on base text |",
             "| --------- | -----: | ----: | ----------------------- | ------------------: "
             "| -------------------: | ---------------: | ----------------: |"]
    for (label, replay), per_seed in results.items():
        for i, step in enumerate(r["steps"] for r in per_seed[0]):
            rows = [seed_rows[i] for seed_rows in per_seed]
            ks = [r["k"] for r in rows]
            half = max((r["hi"] - r["lo"]) / 2 for r in rows)
            rates = [r["k"] / r["n"] for r in rows]
            lines.append(
                f"| {label} | {100 * replay:.0f}% | {step} | {', '.join(map(str, ks))} | "
                f"{100 * half:.0f} | {100 * (max(rates) - min(rates)):.0f} | "
                f"{np.mean([r['new_loss'] for r in rows]):.2f} | "
                f"{np.mean([r['base_loss'] for r in rows]):.2f} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--study", choices=sorted(STUDIES), required=True)
    opts = parser.parse_args(argv)
    t0 = time.time()
    setup = pretrain()
    print(f"pretrained the base ({time.time() - t0:.0f}s)", flush=True)
    results = run_study(opts.study, setup)
    print(table(results))
    print(f"\ntotal time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
