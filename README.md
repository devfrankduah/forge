# Forge

[![CI](https://github.com/devfrankduah/forge/actions/workflows/ci.yml/badge.svg)](https://github.com/devfrankduah/forge/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-numpy%20only-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

Fine-tuning teaches a trained language model something new. LoRA does that by training a small
add-on, called an adapter, and leaving the model's own weights alone. Forge is LoRA written from
scratch in NumPy, with every forward and backward pass by hand, for a transformer small enough to
train on a laptop in seconds. It has two relatives of LoRA too: DoRA, and a LoRA layer over
weights stored as 8-bit integers, after QLoRA.

It's for learning how these methods work and for small experiments. I used it to ask
[whether LoRA forgets less](#what-i-found) than ordinary fine-tuning.
[docs/concepts/lora-dora-qlora.md](docs/concepts/lora-dora-qlora.md) explains all three in plain
language.

## Try it

You need Python 3.11 or newer (`python3 --version` shows yours) and NumPy.

```bash
git clone https://github.com/devfrankduah/forge.git
cd forge
python3 -m venv .venv
source .venv/bin/activate
pip install numpy
python -m forge.demo
```

The demo trains a small model on sentences about cats and dogs, freezes it, and fine-tunes it on
Shakespeare with LoRA. Four lines of what one run printed:

```
training 5120 adapter params out of 104064 (4.9% of the model)
base model (trained on A) sample:  'the mat the cat sat on the mat and the dog r'
LORA-tuned (adapted to B) sample:  'the mind to bat o be on theothat in tishes b'
base weights unchanged by fine-tuning? True
```

The second sample has Shakespeare's letters and few of the words, because the model is tiny and
trains for seconds. The other commands:

| Command | What it does |
| ------- | ------------ |
| `python -m forge.demo --method dora` | the same demo with DoRA |
| `python -m forge.compare_dora` | compares LoRA and DoRA on one controlled fitting task |
| `python -m forge.web` | serves a local dashboard at http://localhost:8000 (change the port with `--port`) |
| `python tests/test_forge.py` | runs the tests |

In your own code, from the cloned folder:

```python
import numpy as np
from forge.backbone.data import CharDataset
from forge.backbone.model import GPT
from forge.backbone.optimizer import Adam
from forge.adapt import apply_lora, lora_params_and_grads, count_params

text = "to be or not to be that is the question " * 40
ds = CharDataset(text, block_size=16)
model = GPT(vocab_size=ds.vocab_size, d_model=32, n_heads=2, n_layers=2, block_size=16)

apply_lora(model, rank=4, alpha=8.0)          # or method="dora"
print(count_params(model))                    # (trainable, total)

opt, rng = Adam(lr=5e-3), np.random.default_rng(0)
for _ in range(100):
    x, y = ds.get_batch(16, rng)
    _, loss = model.forward(x, y)
    model.backward()
    opt.step(lora_params_and_grads(model))   # only the adapters move
```

On Windows, use Command Prompt, with `py` instead of `python3` and
`.venv\Scripts\activate` instead of the `source` line. (PowerShell blocks that script by
default.) The `python3` that comes with Apple's developer tools is 3.9: get a newer one from
[python.org](https://www.python.org/downloads/) or with `brew install python`, then open a new
terminal. On Debian and Ubuntu you also need the `python3-venv` package.

## What I found

I trained a small model to always follow "my pet is a " with "kiwi", then fine-tuned it on
unrelated text and counted how often it still did.

- Both kinds of fine-tuning erased it within 50 steps, from 199 in 200 samples to none. LoRA held on for
  more steps because it learned the new text more slowly.
- Mixing 5% of the old text into the new brought it back after ordinary fine-tuning, to 176 in
  200 on average over ten runs. The same mix gave LoRA 31.
- Nearly all of that was the old text teaching the fact again. With the fact taken out of it,
  ordinary fine-tuning got nothing back in any run.

[docs/forgetting-summary.md](docs/forgetting-summary.md) says it in two pages, with the limits of
such a small experiment. [docs/behavior-shift.md](docs/behavior-shift.md) and
[docs/forgetting.md](docs/forgetting.md) have every number.

## What it can't do

- It can't load a published model's weights. The models are tiny, read one character at a time
  and run on a CPU.
- Only attention's query and value projections get adapters, and the 8-bit layer is one layer on
  its own.

[docs/limits.md](docs/limits.md) has the rest.

## More

- [Each claim and the test behind it](docs/tests.md). The hand-written gradients are checked
  against numerical ones.
- [What each file is for](docs/files.md)

Forge is finished: I fix bugs and don't add features.

Related: [glassbox](https://github.com/devfrankduah/glassbox) is the transformer that forge has a
copy of. [cleave](https://github.com/devfrankduah/cleave) is a tokenizer that glassbox can use.
[winnow](https://github.com/devfrankduah/winnow) shows when the tools an AI app uses have changed.

## License

MIT. See [LICENSE](LICENSE).
