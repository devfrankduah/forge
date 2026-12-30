# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy==2.6.0", "torch==2.16.0", "transformers==5.27.1", "peft==0.22.0",
#     "glassbox @ git+https://github.com/devfrankduah/glassbox@d3a7e09228e8c0a14004f3a3738354fa1cf9f646",
#     "cleave @ git+https://github.com/devfrankduah/cleave@d5ed9f11d3d2858668dc736727462abead850f17",
# ]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///
"""Fine-tune the GPT-2 that OpenAI published with forge's LoRA, next to PEFT doing the same.

    uv run experiments/gpt2_lora.py run     downloads what it needs, and writes gpt2_lora_results.json
    python experiments/gpt2_lora.py         prints the tables in docs/gpt2.md

cleave turns the text into tokens, glassbox loads the weights and runs the model, and forge adapts
it and trains the adapters, all in NumPy. PEFT does the same to Hugging Face's GPT-2 in PyTorch,
from the same adapters and on the same batches, so the loss has to be the same at every step.

GPT-2 keeps Q, K and V of all its heads in one matrix, and forge has an adapter for each head's Q
and each head's V. So on PyTorch's side that matrix is cut into 36 linear layers, which together
give what it gave before (that's checked), and PEFT puts its adapters on 24 of them. Everything is
in 64-bit numbers, so that a difference that isn't rounding would show. Printing needs only NumPy.
"""

from __future__ import annotations

import json
import pathlib
import platform
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.seed_spread import shakespeare  # noqa: E402

RESULTS = ROOT / "experiments" / "gpt2_lora_results.json"
FOLDER = ROOT / "forge_out" / "gpt2"
STEPS, LOOK_EVERY, BATCH, WINDOW, SEED = 100, 25, 4, 128, 0
RANK, ALPHA, LEARNING_RATE = 4, 8.0, 1e-3
HELD_OUT_BATCHES = 8
PROMPT, NEW_TOKENS = "ROMEO:\n", 60
LIMIT = 1e-9        # the largest difference in the loss, as a part of it. Set before the first run


def in_64_bits(model):
    """glassbox's model, with every weight as a 64-bit number."""
    import numpy as np
    model.tok_emb, model.pos_emb = model.tok_emb.astype(np.float64), model.pos_emb.astype(np.float64)
    parts = [model.ln_f]
    for block in model.blocks:
        parts += [block.ln1, block.ln2, block.attn, block.ff, *block.attn.heads]
    for part in parts:
        for name, value in vars(part).items():
            if isinstance(value, np.ndarray):
                setattr(part, name, value.astype(np.float64))
    return model


def cut_into_heads(c_attn, n_heads):
    """GPT-2's one matrix for Q, K and V as a linear layer for each head's Q, K and V."""
    import torch

    class Heads(torch.nn.Module):
        def __init__(self):
            super().__init__()
            pieces = zip(c_attn.weight.chunk(3 * n_heads, dim=1), c_attn.bias.chunk(3 * n_heads), strict=True)
            layers = []
            for weight, bias in pieces:
                layer = torch.nn.Linear(*weight.shape, dtype=weight.dtype)
                layer.weight, layer.bias = (torch.nn.Parameter(each.detach().clone()) for each in (weight.T, bias))
                layers.append(layer)
            self.q, self.k, self.v = (torch.nn.ModuleList(layers[at:at + n_heads]) for at in range(0, 3 * n_heads, n_heads))

        def forward(self, x):
            return torch.cat([layer(x) for part in (self.q, self.k, self.v) for layer in part], dim=-1)

    return Heads()


def adapted_by_peft(theirs, ours):
    """PEFT's adapters on each head's Q and V, starting from forge's. Returns the pairs of forge's
    array and PEFT's parameter, which holds the transpose of it."""
    import peft
    import torch
    config = peft.LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=r".*\.c_attn\.[qv]\.\d+", lora_dropout=0.0, bias="none")
    peft.inject_adapter_in_model(config, theirs)
    pairs = []
    for block, layer in zip(ours.blocks, theirs.transformer.h, strict=True):
        for part in "qv":
            for head, module in zip(block.attn.heads, getattr(layer.attn.c_attn, part), strict=True):
                for letter, side in (("A", module.lora_A), ("B", module.lora_B)):
                    array = getattr(head, letter + part)
                    side["default"].weight.data = torch.tensor(array.T)
                    pairs.append((letter + part, array, side["default"].weight))
    trainable = {id(p) for p in theirs.parameters() if p.requires_grad}
    if trainable != {id(p) for _, _, p in pairs}:
        raise ValueError("PEFT trains something else than forge does")
    return pairs


def apart(ours, theirs):
    """The largest difference between two arrays, as a part of the second one's typical size."""
    import numpy as np
    return float(np.max(np.abs(ours - theirs)) / np.sqrt(np.mean(theirs ** 2)))


def run():
    import resource          # not on Windows, where printing the tables still works

    import numpy as np
    import peft
    import torch
    import transformers
    from cleave.gpt2 import GPT2Tokenizer, fetch_merges
    from glassbox.data import BPEDataset, generate
    from glassbox.gpt2 import fetch_weights, load_gpt2

    from forge.adapt import apply_lora, base_unchanged, count_params, lora_params_and_grads, snapshot_base
    from forge.backbone.optimizer import Adam

    FOLDER.mkdir(parents=True, exist_ok=True)
    weights, tokenizer = fetch_weights(FOLDER / "model.safetensors"), GPT2Tokenizer.load(fetch_merges(FOLDER / "merges.bpe"))
    text = shakespeare()
    cut = len(text) * 9 // 10
    new_text, held_out = (BPEDataset(part, WINDOW, tokenizer=tokenizer) for part in (text[:cut], text[cut:]))
    rng = np.random.default_rng(SEED)
    held_out_batches = [held_out.get_batch(BATCH, rng) for _ in range(HELD_OUT_BATCHES)]
    print(f"{len(new_text.data):,} tokens to train on, {len(held_out.data):,} held out", flush=True)

    ours = in_64_bits(load_gpt2(weights))
    ids = held_out_batches[0][0]
    config = transformers.GPT2Config()          # its defaults are the published model's
    config.save_pretrained(FOLDER)              # so that both sides read the same file
    theirs = transformers.GPT2LMHeadModel.from_pretrained(FOLDER, dtype=torch.float64).eval()
    with torch.no_grad():
        whole = theirs(torch.tensor(ids)).logits.numpy()
        for layer in theirs.transformer.h:
            layer.attn.c_attn = cut_into_heads(layer.attn.c_attn, config.n_head)
        in_pieces = theirs(torch.tensor(ids)).logits.numpy()
    before = {"cutting the matrix changes the logits by": apart(in_pieces, whole),
              "logits": apart(ours.forward(ids)[0], whole)}
    print(before, flush=True)
    del whole, in_pieces

    def write():
        return generate(ours, new_text, PROMPT, NEW_TOKENS, seed=SEED, temperature=0.8)

    texts = {"before": write()}
    # snapshot_base wants the gradients of every weight, so it comes after one step backward.
    ours.forward(*held_out_batches[0])
    ours.backward()
    frozen = snapshot_base(ours)
    apply_lora(ours, rank=RANK, alpha=ALPHA, seed=SEED)
    for block in ours.blocks:
        for head in block.attn.heads:
            for name in ("Aq", "Bq", "Av", "Bv"):
                setattr(head, name, getattr(head, name).astype(np.float64))
    pairs = adapted_by_peft(theirs, ours)
    our_adam, their_adam = Adam(lr=LEARNING_RATE), torch.optim.Adam([p for _, _, p in pairs], lr=LEARNING_RATE)

    def their_loss(x, y):
        return torch.nn.functional.cross_entropy(theirs(torch.tensor(x)).logits.flatten(0, 1), torch.tensor(y).flatten())

    def look(step):
        with torch.no_grad():
            found = [float(np.mean([loss(x, y) for x, y in held_out_batches]))
                     for loss in (lambda x, y: float(ours.forward(x, y)[1]), lambda x, y: float(their_loss(x, y)))]
        print(f"after {step} steps, the loss on the held-out text: {found}", flush=True)
        return {"step": step, "forge": found[0], "peft": found[1]}

    losses, looks, seconds, gradients = [], [look(0)], [0.0, 0.0], {}
    for step in range(1, STEPS + 1):
        x, y = new_text.get_batch(BATCH, rng)
        start = time.perf_counter()
        our_loss = float(ours.forward(x, y)[1])
        ours.backward()
        grads = lora_params_and_grads(ours)
        middle = time.perf_counter()
        loss = their_loss(x, y)
        their_adam.zero_grad()
        loss.backward()
        seconds = [seconds[0] + middle - start, seconds[1] + time.perf_counter() - middle]
        losses.append([our_loss, float(loss)])
        if step in (1, 2, STEPS):       # B starts at zero, so A only has a gradient from the second step on
            by_id = {id(param): grad for param, grad in grads}
            gradients[str(step)] = {name: max(apart(by_id[id(array)], p.grad.numpy().T) for each, array, p in pairs if each == name)
                                    for name in (("Bq", "Bv") if step == 1 else ("Aq", "Bq", "Av", "Bv"))}
        our_adam.step(grads)
        their_adam.step()
        print(f"step {step}: {our_loss:.12f} {float(loss):.12f}", flush=True)
        if step % LOOK_EVERY == 0:
            looks.append(look(step))
    adapters = {name: max(apart(array, p.detach().numpy().T) for each, array, p in pairs if each == name)
                for name in ("Aq", "Bq", "Av", "Bv")}
    texts["after"] = write()
    trained, total = count_params(ours)
    results = {
        "date": time.strftime("%Y-%m-%d", time.gmtime()), "system": platform.platform(), "python": platform.python_version(),
        "numpy": np.__version__, "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
        "settings": {"rank": RANK, "alpha": ALPHA, "learning rate": LEARNING_RATE, "batch": BATCH, "window": WINDOW},
        "tokens": [len(new_text.data), len(held_out.data)], "trained": trained, "total": total, "before": before,
        "losses": losses, "held out": looks, "gradients": gradients, "adapters": adapters,
        "frozen": base_unchanged(ours, frozen), "seconds a step": [round(each / STEPS, 2) for each in seconds],
        # Linux counts the memory in KB, and a Mac in bytes
        "memory in GB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6), 1),
        "texts": texts}
    RESULTS.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in results.items() if key != "losses"}, indent=1))
    if not agree(results) or not results["frozen"]:
        raise SystemExit("forge and PEFT don't agree")


def agree(results):
    """Whether forge's loss is within LIMIT of PEFT's at every step, and on the held-out text, where
    the last look comes after the last step. A loss that isn't a number agrees with nothing."""
    pairs = results["losses"] + [[look["forge"], look["peft"]] for look in results["held out"]]
    return all(abs(ours - theirs) <= LIMIT * theirs for ours, theirs in pairs)


def worst(losses):
    """The largest difference between forge's loss and PEFT's at any step, as a part of the loss."""
    return max(abs(ours - theirs) / theirs for ours, theirs in losses)


def markdown():
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    out = ["| Step | Loss with forge | Loss with PEFT | Apart by |", "| ---: | --------------: | -------------: | -------: |"]
    for step in (1, 2, 5, *range(10, len(results["losses"]) + 1, 10)):
        ours, theirs = results["losses"][step - 1]
        out.append(f"| {step} | {ours:.12f} | {theirs:.12f} | {abs(ours - theirs):.0e} |")
    out += ["", "| Steps | Loss on the held-out text, with forge | with PEFT |", "| ----: | ------------------------------------: | --------: |"]
    out += [f"| {each['step']} | {each['forge']:.10f} | {each['peft']:.10f} |" for each in results["held out"]]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
    elif not sys.argv[1:]:
        print(markdown())
    else:
        raise SystemExit(__doc__)
