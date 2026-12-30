# Forge

[![CI](https://github.com/devfrankduah/forge/actions/workflows/ci.yml/badge.svg)](https://github.com/devfrankduah/forge/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-numpy%20only-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

Fine-tuning teaches a trained language model something new. Ordinary fine-tuning changes every
number in the model (its weights), and that usually takes about four times the memory of the model
itself. LoRA leaves the weights alone and trains a small add-on next to them, called an adapter, so
it needs little more than the model.

Forge is LoRA written from scratch in NumPy, down to the gradients, which a library like PyTorch
would work out for you. The model it tunes is tiny and trains on a laptop in seconds.
[On the real GPT-2](#on-the-real-gpt-2) it gives the same loss as PEFT, the library most people use. It has two
variations as well: DoRA, which also trains how large the weights are, and one LoRA layer whose
weights are stored in 8 bits, the idea behind QLoRA.

It's for learning how these methods work and for small experiments. I used it to ask
[whether LoRA forgets less](#does-lora-forget-less) than ordinary fine-tuning. In my test it
didn't. [docs/concepts/lora-dora-qlora.md](docs/concepts/lora-dora-qlora.md) explains all three
methods in plain language.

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

The demo trains a small model on sentences about cats and dogs (A). Then it trains only an adapter
on Shakespeare (B). Four lines of what one run printed:

```
training 5120 adapter params out of 104064 (4.9% of the model)
base model (trained on A) sample:  'the mat the cat sat on the mat and the dog r'
LORA-tuned (adapted to B) sample:  'the mind to bat o be on theothat in tishes b'
base weights unchanged by fine-tuning? True
```

The second sample has moved from cats and dogs toward Shakespeare. Few of its words are real,
because the model is tiny and trains for seconds. The other commands:

| Command | What it does |
| ------- | ------------ |
| `python -m forge.demo --method dora` | the same demo with DoRA |
| `python -m forge.compare_dora` | gives LoRA and DoRA the same small matrix to imitate and prints how close each one gets |
| `python -m forge.web` | opens a page at http://localhost:8000 where you can train, tune and compare a model (change the port with `--port`) |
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
# forge/demo.py trains the model here first. This one starts from random weights.

apply_lora(model, rank=4, alpha=8.0)          # the adapter's size and strength, or method="dora"
print(count_params(model))                    # (trainable, total)

opt, rng = Adam(lr=5e-3), np.random.default_rng(0)
for _ in range(100):
    x, y = ds.get_batch(16, rng)
    _, loss = model.forward(x, y)
    model.backward()
    opt.step(lora_params_and_grads(model))   # only the adapters move
print(loss)                                   # about 1.5, from 3.0 before the first step
```

On Windows, use Command Prompt, with `py` instead of `python3` and
`.venv\Scripts\activate` instead of the `source` line. (PowerShell blocks that script by
default.) The `python3` that comes with Apple's developer tools is 3.9: get a newer one from
[python.org](https://www.python.org/downloads/) or with `brew install python`, then open a new
terminal. On Debian and Ubuntu you also need the `python3-venv` package.

## On the real GPT-2

Forge also fine-tuned the smallest GPT-2 that OpenAI published, 124 million numbers, on Shakespeare. PEFT did the
same beside it in PyTorch. At each of 100 steps their losses were the same up to rounding, and the loss on
text kept out of the fine-tuning fell from 4.60 to 3.59. [docs/gpt2.md](docs/gpt2.md) has every number, and what GPT-2
wrote before and after.

`uv run experiments/gpt2_lora.py run` does it again, on Linux or a Mac with [uv](https://docs.astral.sh/uv/). It used
7.9 GB of memory on GitHub's machine and took 22 minutes.

## Does LoRA forget less?

In this test, no. I trained a small model until it finished "my pet is a " with "kiwi" 199 times
in 200. Then I fine-tuned it on a Shakespeare passage that never says either word, and counted
"kiwi" in 200 answers again. These are averages over ten runs:

| What was trained | On the new text only | With 5% of the old text mixed in | The same, with "kiwi" taken out of the old text |
| ---------------- | -------------------: | -------------------------------: | ----------------------------------------------: |
| every weight | 0 | 176 | 0 |
| a LoRA adapter | 0 | 31 | 0.4 |

- **Both forgot it completely**, within 50 steps. LoRA held on for more of them, because it
  learned the new text more slowly.
- **Mixing in old text brings the fact back by teaching it again.** The last column shows that:
  without the fact in it, the old text saved next to nothing.
- **One run can mislead you.** Ten LoRA runs that differed only in their random seed forgot at
  different moments. It's the same on [two open models](docs/seed-spread.md) of 360 and 600
  million parameters: after 50 steps with a LoRA adapter, one run of the smaller one said "kiwi"
  196 times in 200 and another 18 times.

[docs/forgetting-summary.md](docs/forgetting-summary.md) says it in two pages, with the limits of
such a small experiment. [docs/behavior-shift.md](docs/behavior-shift.md) and
[docs/forgetting.md](docs/forgetting.md) have every number.

## What it can't do

- It can't load a published model's weights by itself. For GPT-2 it needs glassbox and cleave, as above. Its own
  models are tiny, read one character at a time and run on a CPU.
- Adapters go on two of the four weight matrices in each attention layer (query and value) and
  nowhere else. The 8-bit version is a single layer to study. A whole model can't use it.

[docs/limits.md](docs/limits.md) has the rest.

## More

- [Each claim and the test behind it](docs/tests.md). The hand-written gradients are checked
  against numerical ones, and against [PEFT](https://github.com/huggingface/peft), the library most
  people use for LoRA.
- [What each file is for](docs/files.md)

Forge is finished: I fix bugs and don't add features.

Related: [glassbox](https://github.com/devfrankduah/glassbox) is the transformer that forge has a
copy of. [cleave](https://github.com/devfrankduah/cleave) is a tokenizer that glassbox can use.
[winnow](https://github.com/devfrankduah/winnow) shows when the tools an AI app uses have changed.

## License

MIT. See [LICENSE](LICENSE).
