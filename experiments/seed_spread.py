"""Is the spread between seeds wider than one run's interval on a real language model?

    pip install torch transformers peft
    python experiments/seed_spread.py run     needs a GPU for hours, writes seed_spread_results.json
    python experiments/seed_spread.py         prints docs/seed-spread.md's tables

docs/seed-spread.md is the plan. It was committed before the first run. The setup is that
of forge/forgetting.py with an open model in place of the tiny one: teach it that "my pet
is a" goes on with "kiwi", fine-tune copies of it on text that never says so, and count
how often it still does. What's complete in the results, for one model and one way to train
it, isn't run again, so a run that was cut off can go on. Printing the tables needs only NumPy.
"""

from __future__ import annotations

import copy
import hashlib
import json
import pathlib
import sys
import time
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forge.behavior_shift import base_corpus, wilson_interval  # noqa: E402

RESULTS = ROOT / "experiments" / "seed_spread_results.json"
MODELS = {"HuggingFaceTB/SmolLM2-360M": "f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
          "Qwen/Qwen3-0.6B-Base": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"}
SHAKESPEARE = ("https://raw.githubusercontent.com/karpathy/char-rnn/"
               "370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt")
SHAKESPEARE_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
PROMPT, TARGET = "my pet is a", " kiwi"

STEPS, N_SAMPLES, SEEDS = (0, 10, 20, 50, 100, 200), 200, tuple(range(10))
BATCH, WINDOW = 16, 64
RANK, ALPHA = 4, 8
TEACHING_LR, TAUGHT, MOST_TEACHING = 3e-5, 0.99, 400
# Slowest first. The pilot picks one for each model and method.
LEARNING_RATES = {"LoRA": (1e-4, 3e-4, 1e-3), "every weight": (1e-5, 3e-5, 1e-4)}
PILOT_SEEDS = (100, 101)
P_LIMIT = 0.05 / 20         # five checkpoints, two methods, two models
SIMULATIONS = 100_000


# --- the runs ---------------------------------------------------------------

def changing(rows):
    """At how many checkpoints is the behavior neither there nor gone?"""
    return sum(0.05 < row["exact"] < 0.95 for row in rows)


def pick(pilot):
    """The learning rate with the most checkpoints where the behavior is changing. The
    slower one, if two have the same number."""
    return max(pilot, key=lambda lr: (sum(map(changing, pilot[lr])), -lr))


class Runs:
    """Everything that needs PyTorch, for one model."""

    def __init__(self, name, revision, shakespeare):
        import peft
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.peft = torch, peft
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)

        def encode(text):
            return np.array(tokenizer.encode(text, add_special_tokens=False))
        self.decode = tokenizer.batch_decode
        self.prompt, self.target = encode(PROMPT), encode(PROMPT + TARGET)[len(encode(PROMPT)):]
        if self.decode([self.target])[0] != TARGET:
            raise ValueError(f"{name} joins the prompt and the answer in one token")
        cut = len(shakespeare) * 9 // 10
        self.old_text = encode(base_corpus())
        self.new_text, self.held_out = encode(shakespeare[:cut]), encode(shakespeare[cut:])
        self.base = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.float32)
        self.base.config.use_cache = False

    def batch(self, text, rng):
        starts = rng.integers(0, len(text) - WINDOW, size=BATCH)
        return self.torch.tensor(np.stack([text[i:i + WINDOW + 1] for i in starts])).cuda()

    def loss(self, model, windows):
        logits = model(windows[:, :-1]).logits
        return self.torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), windows[:, 1:].flatten())

    def train(self, model, optimizer, text, rng, steps):
        for _ in range(steps):
            optimizer.zero_grad()
            self.loss(model, self.batch(text, rng)).backward()
            optimizer.step()

    def exact(self, model):
        """The probability of the answer's tokens after the prompt."""
        ids = self.torch.tensor(np.concatenate([self.prompt, self.target]))[None].cuda()
        with self.torch.no_grad():
            logs = model(ids).logits[0].double().log_softmax(-1)
        at = np.arange(len(self.prompt) - 1, ids.shape[1] - 1)
        return float(logs[at, ids[0, 1:][at]].sum().exp())

    def measure(self, model, steps):
        torch = self.torch
        torch.manual_seed(1000 + steps)          # the same draws for every run at this step
        ids = torch.tensor(np.tile(self.prompt, (N_SAMPLES, 1))).cuda()
        with torch.no_grad():
            for _ in range(len(self.target) + 2):       # room for another way to spell it
                chances = model(ids).logits[:, -1].double().softmax(-1)
                ids = torch.cat([ids, torch.multinomial(chances, 1)], dim=1)
            fixed = np.random.default_rng(123)
            losses = [np.mean([float(self.loss(model, self.batch(text, fixed))) for _ in range(8)])
                      for text in (self.held_out, self.old_text)]
        said = self.decode(ids[:, len(self.prompt):])
        return {"steps": steps, "k": sum(text.startswith(TARGET) for text in said),
                "exact": self.exact(model), "new_loss": losses[0], "old_loss": losses[1]}

    def teach(self):
        """Trains the base until it gives the answer. Returns how many steps that took."""
        model, rng = self.base.cuda(), np.random.default_rng(0)
        optimizer = self.torch.optim.Adam(model.parameters(), lr=TEACHING_LR)
        for done in range(0, MOST_TEACHING + 1, 25):
            if self.exact(model) >= TAUGHT:
                break
            self.train(model, optimizer, self.old_text, rng, 25)
        else:
            raise RuntimeError(f"not taught after {MOST_TEACHING} steps")
        self.base = model.cpu()
        return done

    def fine_tune(self, method, lr, seed):
        self.torch.manual_seed(seed)            # LoRA's random start
        model = copy.deepcopy(self.base)
        if method == "LoRA":
            model = self.peft.get_peft_model(model, self.peft.LoraConfig(
                r=RANK, lora_alpha=ALPHA, target_modules=["q_proj", "v_proj"], lora_dropout=0.0))
        model.cuda()
        optimizer = self.torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
        rng, done, rows = np.random.default_rng(seed), 0, []
        for steps in STEPS:
            self.train(model, optimizer, self.new_text, rng, steps - done)
            done = steps
            rows.append(self.measure(model, steps))
        return rows


def missing(results, name):
    """The ways to train this model that don't have all their seeds yet. One that was cut off
    starts again, because every seed has to start from the same taught model."""
    done = results["models"].get(name, {"methods": {}})["methods"]
    return [method for method in LEARNING_RATES if len(done.get(method, {"seeds": ()})["seeds"]) < len(SEEDS)]


def shakespeare():
    """Tiny Shakespeare, if it's still the same file."""
    with urllib.request.urlopen(SHAKESPEARE, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHAKESPEARE_SHA256:
        raise ValueError(f"{SHAKESPEARE} has changed")
    return data.decode("utf-8")


def run():
    import peft
    import torch
    import transformers
    text = shakespeare()
    results = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {"models": {}}
    for name, revision in MODELS.items():
        if not (left := missing(results, name)):
            continue
        start = time.time()
        runs = Runs(name, revision, text)
        found = results["models"].setdefault(name, {"revision": revision, "methods": {}})
        about = {"teaching_steps": runs.teach(), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                 "transformers": transformers.__version__, "peft": peft.__version__}
        print(f"{name}: taught in {about['teaching_steps']} steps, {time.time() - start:.0f} s", flush=True)
        for method in left:
            rates = LEARNING_RATES[method]
            pilot = {lr: [runs.fine_tune(method, lr, seed) for seed in PILOT_SEEDS] for lr in rates}
            chosen = pick(pilot)
            each = found["methods"][method] = {**about, "pilot": {str(lr): rows for lr, rows in pilot.items()},
                                               "learning_rate": chosen, "seeds": []}
            print(f"  {method}: learning rate {chosen}, {time.time() - start:.0f} s", flush=True)
            for seed in SEEDS:
                each["seeds"].append(runs.fine_tune(method, chosen, seed))
                print(f"    seed {seed}: {[row['k'] for row in each['seeds'][-1]]}, "
                      f"{time.time() - start:.0f} s", flush=True)
                RESULTS.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


# --- what they say ----------------------------------------------------------

def spread_p_value(counts, n=N_SAMPLES):
    """How often ten runs with one and the same rate would differ by at least this much,
    from sampling alone."""
    rng = np.random.default_rng(0)
    draws = rng.binomial(n, sum(counts) / (n * len(counts)), size=(SIMULATIONS, len(counts)))
    return float(np.mean(np.ptp(draws, axis=1) >= max(counts) - min(counts)))


def compare(rows, n=N_SAMPLES):
    """One checkpoint of ten runs, by the plan's rule."""
    counts = [row["k"] for row in rows]
    intervals = [wilson_interval(k, n) for k in counts]
    spread, width = (max(counts) - min(counts)) / n, max(high - low for low, high in intervals)
    p = spread_p_value(counts, n)
    return {"counts": counts, "spread": spread, "width": width, "p": p,
            "wider": spread > width and p < P_LIMIT}


def covered(rows, n=N_SAMPLES):
    """Of every pair of runs, how often one's interval holds the other's exact rate."""
    intervals = [wilson_interval(row["k"], n) for row in rows]
    held = [low <= other["exact"] <= high for i, (low, high) in enumerate(intervals)
            for j, other in enumerate(rows) if i != j]
    return float(np.mean(held))


def markdown():
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    out = ["| Model | Trained | Steps | \"kiwi\" in 200, per seed | Spread, points | Widest interval, points "
           "| p | Wider? | Exact rates, lowest to highest | One interval holds another seed's rate |",
           "| ----- | ------- | ----: | ----------------------- | -------------: | ----------------------: "
           "| -: | ------ | ------------------------------- | -------------------------------------: |"]
    for name, model in results["models"].items():
        for method, each in model["methods"].items():
            for at, steps in enumerate(STEPS):
                rows = [seed[at] for seed in each["seeds"]]
                found, exact = compare(rows), [row["exact"] for row in rows]
                p = f"{found['p']:.4f}" if found["p"] >= 0.0001 else "under 0.0001"
                out.append(f"| {name.split('/')[1]} | {method} | {steps} | {', '.join(map(str, found['counts']))} "
                           f"| {100 * found['spread']:.1f} | {100 * found['width']:.1f} | {p} "
                           f"| {'yes' if found['wider'] else 'no'} | {min(exact):.1%} to {max(exact):.1%} "
                           f"| {covered(rows):.0%} |")
    out += ["", "| Model | Trained | Learning rate | Steps | Loss on new text | Loss on the old text |",
            "| ----- | ------- | ------------: | ----: | ---------------: | -------------------: |"]
    for name, model in results["models"].items():
        for method, each in model["methods"].items():
            for at, steps in enumerate(STEPS):
                new, old = (np.mean([seed[at][key] for seed in each["seeds"]]) for key in ("new_loss", "old_loss"))
                out.append(f"| {name.split('/')[1]} | {method} | {each['learning_rate']:g} | {steps} "
                           f"| {new:.2f} | {old:.2f} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
    elif not sys.argv[1:]:
        print(markdown())
    else:
        raise SystemExit(__doc__)
