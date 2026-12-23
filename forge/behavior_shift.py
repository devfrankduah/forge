"""
behavior_shift.py: does fine-tuning on unrelated text undo what the base learned?

    python -m forge.behavior_shift

A small base model is pretrained on text in which one fact always holds: "my
pet is a " is followed by "kiwi". Copies of it are then fine-tuned on text that
never mentions pets or kiwis, in two ways: LoRA adapters only, with the base
frozen, and every weight. Data, steps, learning rate and seed are the same for
both. After fine-tuning we prompt "my pet is a " N times, sample four
characters at temperature 1, and count how often they spell "kiwi". The count
is reported as a rate with a 95% Wilson interval, next to the exact probability
the model gives "kiwi" and the loss it reached on the new text, since forgetting
only means something next to how much was learned.

What this can and can't show is in docs/behavior-shift.md.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from .adapt import apply_lora, lora_params_and_grads
from .backbone.data import CharDataset
from .backbone.model import GPT
from .backbone.optimizer import Adam

PROMPT, TARGET = "my pet is a ", "kiwi"
FILLER = ["the cat sat on the mat", "a dog ran in the sun", "the sun is warm today",
          "we walk to the park", "the bird sings at dawn", "a cup of tea is hot"]
UNRELATED = ("to be or not to be that is the question whether tis nobler in the mind "
             "to suffer the slings and arrows of outrageous fortune or to take arms "
             "against a sea of troubles and by opposing end them ") * 20

MODEL = dict(d_model=64, n_heads=4, n_layers=2, block_size=32, arch="gpt2")
PRETRAIN_STEPS, PRETRAIN_LR = 600, 3e-3
FT_STEPS = (0, 5, 10, 20, 50, 200, 800)
FT_RUNS = (("LoRA r=4", "lora", 3e-3), ("full fine-tune", "full", 3e-3),
           ("LoRA r=4, lr 1e-2", "lora", 1e-2))
N_SAMPLES = 200
# the steps where the behavior breaks, repeated with other fine-tuning seeds,
# because the Wilson interval covers sampling noise and not training noise
SEED_CHECK_STEPS = (5, 10, 20, 50)
SEED_CHECK_SEEDS = (1, 2)
Z95 = 1.959963984540054


def wilson_interval(k, n, z=Z95):
    """95% Wilson score interval for k successes in n trials. Unlike the
    normal approximation it stays inside [0, 1] and is sensible at 0 and n."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k={k}, n={n}")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def base_corpus(n_sentences=300, seed=0, with_fact=True):
    """Filler sentences in random order, with the fact in about one in four.
    with_fact=False leaves the fact sentences out and keeps the same filler in
    the same order."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_sentences):
        if rng.random() < 0.25:
            if with_fact:
                out.append(PROMPT + TARGET)
        else:
            out.append(FILLER[int(rng.integers(len(FILLER)))])
    return " ".join(out) + " "


def _softmax(logits):
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def sample_rate(model, ds, n, seed, prompt=PROMPT, target=TARGET):
    """Sample len(target) characters after `prompt`, n times in one batch.
    Returns how many samples spell `target` exactly."""
    rng = np.random.default_rng(seed)
    ctx = np.tile(ds.encode(prompt), (n, 1))
    for _ in range(len(target)):
        logits, _ = model.forward(ctx[:, -model.block_size:])
        p = _softmax(logits[:, -1].astype(np.float64))
        u = rng.random(n)[:, None]
        nxt = np.minimum((np.cumsum(p, axis=1) < u).sum(axis=1), p.shape[1] - 1)
        ctx = np.concatenate([ctx, nxt[:, None]], axis=1)
    want = ds.encode(target)
    return int(np.all(ctx[:, -len(target):] == want, axis=1).sum())


def exact_probability(model, ds, prompt=PROMPT, target=TARGET):
    """P(target | prompt) under the model, by teacher forcing."""
    ids = ds.encode(prompt + target)
    logits, _ = model.forward(ids[None, :-1][:, -model.block_size:])
    p = _softmax(logits[0].astype(np.float64))
    steps = p[-len(target):]
    return float(np.prod(steps[np.arange(len(target)), ids[-len(target):]]))


def _train(model, data, steps, params, opt, rng, replay_data=None, replay=0.0):
    """Train `model` on random windows of `data` for `steps` more steps,
    updating only what `params(model)` returns. With replay > 0, each window
    comes from `replay_data` with that probability instead. With no replay it
    draws exactly the random numbers it always did, so earlier results hold."""
    blk = model.block_size
    for _ in range(steps):
        if replay:
            sources = [replay_data if old else data for old in rng.random(16) < replay]
            ix = [rng.integers(0, len(src) - blk - 1) for src in sources]
            x = np.stack([src[i:i + blk] for src, i in zip(sources, ix)])
            y = np.stack([src[i + 1:i + 1 + blk] for src, i in zip(sources, ix)])
        else:
            ix = rng.integers(0, len(data) - blk - 1, size=16)
            x = np.stack([data[i:i + blk] for i in ix])
            y = np.stack([data[i + 1:i + 1 + blk] for i in ix])
        model.forward(x, y)
        model.backward()
        opt.step(params(model))


def _eval_loss(model, data, seed=123, batches=8):
    rng = np.random.default_rng(seed)
    blk = model.block_size
    total = 0.0
    for _ in range(batches):
        ix = rng.integers(0, len(data) - blk - 1, size=16)
        x = np.stack([data[i:i + blk] for i in ix])
        y = np.stack([data[i + 1:i + 1 + blk] for i in ix])
        total += float(model.forward(x, y)[1])
    return total / batches


def pretrain(steps=PRETRAIN_STEPS):
    """Train the base model on the corpus with the fact in it. Returns
    (base, dataset, base_data, new_data); run() only ever fine-tunes copies."""
    base_text = base_corpus()
    ds = CharDataset(base_text + UNRELATED, block_size=MODEL["block_size"])
    base_data, new_data = ds.encode(base_text), ds.encode(UNRELATED)
    base = GPT(vocab_size=ds.vocab_size, seed=0, **MODEL)
    _train(base, base_data, steps, lambda m: m.params_and_grads(),
           Adam(lr=PRETRAIN_LR), np.random.default_rng(0))
    return base, ds, base_data, new_data


def run(pretrain_steps=PRETRAIN_STEPS, ft_steps=FT_STEPS, ft_runs=FT_RUNS,
        n=N_SAMPLES, ft_seed=0, verbose=True, setup=None):
    """Fine-tune a copy of the base per run in ft_runs, measuring the behavior
    at each step count in ft_steps. Pass `setup` (from pretrain()) to reuse one
    base across calls; otherwise it pretrains its own. Returns result dicts."""
    base, ds, base_data, new_data = setup or pretrain(pretrain_steps)

    results = []
    for label, method, lr in ft_runs:
        model = copy.deepcopy(base)
        if method == "lora":
            apply_lora(model, rank=4, alpha=8.0, seed=ft_seed)
            params = lora_params_and_grads
        else:
            params = lambda m: m.params_and_grads()  # noqa: E731
        opt, rng, done = Adam(lr=lr), np.random.default_rng(ft_seed), 0
        for steps in ft_steps:
            _train(model, new_data, steps - done, params, opt, rng)
            done = steps
            # the same sampling seed at a given step for every run, so runs
            # differ only in their models, not in their random draws
            k = sample_rate(model, ds, n, seed=1000 + steps)
            lo, hi = wilson_interval(k, n)
            row = dict(run=label, steps=steps, k=k, n=n, rate=k / n, lo=lo, hi=hi,
                       exact=exact_probability(model, ds),
                       new_loss=_eval_loss(model, new_data),
                       base_loss=_eval_loss(model, base_data))
            results.append(row)
            if verbose:
                print(f"{label:18s} step {steps:4d}  kiwi {k:3d}/{n}  "
                      f"[{lo:.2f}, {hi:.2f}]  exact {row['exact']:.3f}  "
                      f"loss new {row['new_loss']:.2f}  base {row['base_loss']:.2f}")
    return results


def main():
    setup = pretrain()                          # one base for every seed
    results = run(setup=setup)
    by_seed = {0: {(r["run"], r["steps"]): r for r in results}}
    for seed in SEED_CHECK_SEEDS:
        rows = run(ft_steps=(0,) + SEED_CHECK_STEPS, ft_seed=seed, verbose=False,
                   setup=setup)
        by_seed[seed] = {(r["run"], r["steps"]): r for r in rows}
    print()
    print("| Fine-tune | Steps | \"kiwi\" rate | 95% Wilson interval | Exact P(\"kiwi\") "
          "| Loss on new text | Loss on base text |")
    print("| --------- | ----: | ----------: | ------------------- | ---------------: "
          "| ---------------: | ----------------: |")
    for r in results:
        print(f"| {r['run']} | {r['steps']} | {r['k']}/{r['n']} ({100 * r['rate']:.0f}%) | "
              f"{100 * r['lo']:.0f} to {100 * r['hi']:.0f}% | {r['exact']:.3f} | "
              f"{r['new_loss']:.2f} | {r['base_loss']:.2f} |")
    seeds = sorted(by_seed)
    print()
    print("| Fine-tune | Steps | " + " | ".join(f"Seed {s}: \"kiwi\", loss on new text" for s in seeds) + " |")
    print("| --------- | ----: | " + " | ".join("---:" for _ in seeds) + " |")
    for label, _, _ in FT_RUNS:
        for steps in SEED_CHECK_STEPS:
            cells = [by_seed[s][(label, steps)] for s in seeds]
            print(f"| {label} | {steps} | "
                  + " | ".join(f"{c['k']}/{c['n']}, {c['new_loss']:.2f}" for c in cells) + " |")


if __name__ == "__main__":
    main()
