"""
forgetting.py: does replaying old data, or the LoRA rank, change how fast the
kiwi behavior is forgotten?

    python -m forge.forgetting --study replay
    python -m forge.forgetting --study clean-replay
    python -m forge.forgetting --study rank

The setup is behavior_shift.py's: one base model pretrained on text where
"my pet is a " is always followed by "kiwi", and copies of it fine-tuned on
text that never mentions either. Two things vary here:

- replay: each training window is drawn from the base corpus with probability
  0, 5% or 20%, and from the new text otherwise. Full fine-tuning and LoRA
  rank 4, both at learning rate 3e-3.
- clean-replay: the same, but the replayed text is the base corpus with
  every "my pet is a kiwi" sentence taken out. A fifth of the base corpus's
  windows hold the whole sentence, so plain replay could be teaching the
  fact again; this condition can't.
- LoRA rank 1, 4 or 16 with no replay. alpha is 2 x rank, so the adapter's
  scale (alpha / rank) matches the rank-4, alpha-8 run in behavior_shift.py.
  16 is the full rank of each head's Q and V projections in this model.

Every configuration is fine-tuned from the same base with ten seeds. At
each checkpoint the behavior is sampled 200 times, and each seed's count gets
a 95% Wilson interval, which covers sampling noise only. The spread between
seeds is reported next to it, because near the break it is much larger.

What this can and can't show is in docs/forgetting.md.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import time

import numpy as np

from .adapt import apply_lora, lora_params_and_grads
from .backbone.optimizer import Adam
from .behavior_shift import (N_SAMPLES, PROMPT, TARGET, _eval_loss, _train, exact_probability,
                             pretrain, sample_rate, wilson_interval)

# behavior_shift.py ran to 800 steps, but every run there had lost the behavior
# by step 50, and 200 keeps each study inside a 20-minute budget on 2 threads
STEPS = (0, 10, 20, 50, 100, 200)
# seeds 0 to 2 are the three runs the first version of this study reported
SEEDS = tuple(range(10))
LR = 3e-3
WITH_FACT, WITHOUT_FACT = "base text", "base text without the fact"
STUDIES = {
    # label, method, LoRA rank (None for full fine-tuning), replay share, replayed text
    "replay": [("full fine-tune", "full", None, r, WITH_FACT) for r in (0.0, 0.05, 0.2)]
              + [("LoRA r=4", "lora", 4, r, WITH_FACT) for r in (0.0, 0.05, 0.2)],
    "clean-replay": [("full fine-tune", "full", None, r, WITHOUT_FACT) for r in (0.05, 0.2)]
                    + [("LoRA r=4", "lora", 4, r, WITHOUT_FACT) for r in (0.05, 0.2)],
    "rank": [(f"LoRA r={k}", "lora", k, 0.0, WITH_FACT) for k in (1, 4, 16)],
}


def replay_text(setup, source):
    """The encoded text replay draws from: the base corpus, or the base corpus
    with the fact sentences taken out. Both come from the setup's own base
    text, so they match whatever corpus pretrain() trained on."""
    base, ds, base_data, new_data = setup
    if source == WITH_FACT:
        return base_data
    return ds.encode(ds.decode(base_data).replace(PROMPT + TARGET + " ", ""))


def fine_tune_copy(base, method, rank, seed):
    """A copy of the base to fine-tune, and the function that returns what
    training updates: the LoRA adapters only, or every weight."""
    model = copy.deepcopy(base)
    if method == "lora":
        apply_lora(model, rank=rank, alpha=2.0 * rank, seed=seed)
        return model, lora_params_and_grads
    return model, lambda m: m.params_and_grads()


def run_config(setup, method, rank, replay, seed, steps=STEPS, n=N_SAMPLES, lr=LR,
               source=WITH_FACT):
    """Fine-tune one copy of the base, measuring the behavior at each step
    count in `steps`. Returns one dict per checkpoint."""
    base, ds, base_data, new_data = setup
    replay_data = replay_text(setup, source)
    model, params = fine_tune_copy(base, method, rank, seed)
    opt, rng, done, rows = Adam(lr=lr), np.random.default_rng(seed), 0, []
    for step in steps:
        _train(model, new_data, step - done, params, opt, rng,
               replay_data=replay_data, replay=replay)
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
    """{(label, replay, replayed text): [rows for seed 0, rows for seed 1, ...]}"""
    out = {}
    for label, method, rank, replay, source in STUDIES[study]:
        out[(label, replay, source)] = [
            run_config(setup, method, rank, replay, s, steps, n, source=source)
            for s in seeds]
    return out


def permutation_p_value(a, b):
    """One-sided exact permutation test over seeds: of all the ways to split
    the runs in a and b into groups of len(a) and len(b), the share whose
    first group adds up to at least sum(a). Small means a's runs really do
    score higher than b's, beyond what the seed-to-seed spread explains."""
    pooled = list(a) + list(b)
    observed = sum(a)
    splits = list(itertools.combinations(pooled, len(a)))
    return sum(sum(group) >= observed for group in splits) / len(splits)


def table(results):
    """One row per configuration and checkpoint: every seed's count, their
    mean, the widest Wilson half-width among them, the spread between seeds,
    and the mean losses."""
    lines = ["| Fine-tune | Replay | Replayed text | Steps | \"kiwi\" in 200, per seed | Mean "
             "| Widest 95% Wilson half-width, points | Spread between seeds, points "
             "| Loss on new text | Loss on base text |",
             "| --------- | -----: | ------------- | ----: | ----------------------- | ---: "
             "| ------------------: | -------------------: | ---------------: "
             "| ----------------: |"]
    for (label, replay, source), per_seed in results.items():
        for i, step in enumerate(r["steps"] for r in per_seed[0]):
            rows = [seed_rows[i] for seed_rows in per_seed]
            ks = [r["k"] for r in rows]
            half = max((r["hi"] - r["lo"]) / 2 for r in rows)
            rates = [r["k"] / r["n"] for r in rows]
            lines.append(
                f"| {label} | {100 * replay:.0f}% | {source if replay else 'none'} | {step} "
                f"| {', '.join(map(str, ks))} | {np.mean(ks):.1f} | "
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
