# LoRA on the real GPT-2

Forge's own models are tiny. Does its LoRA still work on a real one? On 2026-12-30 it fine-tuned the smallest GPT-2 that
OpenAI published, 124 million numbers, on Shakespeare. [PEFT](https://github.com/huggingface/peft), the library that
most people use for LoRA, did the same beside it. **At every one of 100 steps both had the same loss**, up to
rounding: the two were never more than 0.0000000000001 apart.

| Step | Loss with forge | Loss with PEFT | Apart by |
| ---: | --------------: | -------------: | -------: |
| 1 | 4.677309434094 | 4.677309434094 | 2e-15 |
| 2 | 4.646274093268 | 4.646274093268 | 9e-15 |
| 5 | 4.377897041635 | 4.377897041635 | 2e-15 |
| 10 | 3.975731997235 | 3.975731997235 | 3e-15 |
| 20 | 4.153448615148 | 4.153448615148 | 0e+00 |
| 30 | 3.747299211122 | 3.747299211122 | 1e-15 |
| 40 | 3.773725892709 | 3.773725892709 | 8e-15 |
| 50 | 4.050440218410 | 4.050440218410 | 3e-15 |
| 60 | 4.116456245441 | 4.116456245441 | 3e-15 |
| 70 | 3.765564688140 | 3.765564688140 | 2e-14 |
| 80 | 3.681070376419 | 3.681070376419 | 3e-14 |
| 90 | 3.377662322083 | 3.377662322083 | 2e-14 |
| 100 | 3.881844116944 | 3.881844116944 | 1e-14 |

Everything on forge's side runs in NumPy, and its gradients are written by hand. [cleave](https://github.com/devfrankduah/cleave)
turns the text into tokens, [glassbox](https://github.com/devfrankduah/glassbox) loads the weights and runs the
model, and forge adapts it and trains the adapters. PEFT works on Hugging Face's GPT-2 and PyTorch, which finds
the gradients by itself.

## Did it learn?

Yes. The loss on text that was kept out of the fine-tuning went from 4.60 to 3.59, and again both sides agree:

| Steps | Loss on the held-out text, with forge | with PEFT |
| ----: | ------------------------------------: | --------: |
| 0 | 4.5983420327 | 4.5983420327 |
| 25 | 3.7360693593 | 3.7360693593 |
| 50 | 3.6371995613 | 3.6371995613 |
| 75 | 3.6144203192 | 3.6144203192 |
| 100 | 3.5900323574 | 3.5900323574 |

This is what GPT-2 wrote after "ROMEO:" before the training and after it. Most of the words are real now, and it has
picked up the shape of a play. It doesn't make sense.

```text
ROMEO:

KH-XXII:

SKY-XX:

SKY-XX:

SKY-XXXII:

SKY-XXX:

SKY-XXX:

SKY-XXIII:

SKY-XXIV:
```

```text
ROMEO:
What?
O my lord, how am I so!
Fellow-citizens,
in a hand's breadth of pain hath pleasures
My gods
Oake in portholeth a sword.

LUCENETE:
O Lord!

MISSEN:
```

LoRA trained 958,464 numbers next to GPT-2's 124,439,808, which is 0.8%. GPT-2's own weights were the same afterwards.

## How the two were compared

Both sides started from the same weights and the same adapters, and got the same batches: 4 pieces of 128 tokens at each
step. The adapters had rank 4 and alpha 8, and the learning rate was 0.001. All numbers were 64-bit, so that a mistake
couldn't hide in the rounding.

GPT-2 keeps the queries, keys and values of its 12 heads in one matrix. Forge has an adapter for each head's
queries and one for its values. So on PyTorch's side I cut that matrix into 36 pieces, and PEFT put an adapter on 24 of
them. Cutting it changed nothing: the model's output stayed the same, up to 4e-14 of its size.

| Compared | Largest difference, as a part of its size |
| -------- | ----------------------------------------: |
| the loss, at any step | 1e-14 |
| every adapter's gradient, at steps 1, 2 and 100 | 6e-09 |
| every adapter after 100 steps | 1e-10 |

Before the first run I had decided that the loss could differ by at most 1e-9 of its size. The run stops with an error
if it differs by more. After that run I added the loss on the held-out text to the check, because only that shows a
mistake in the last step.

## What this doesn't show

- **It isn't PEFT's usual setup for GPT-2.** That has one adapter for the whole matrix, keys included. This compares the
  calculation, with the same adapters on both sides.
- **It's one run** with one seed and one learning rate, which I didn't tune.
- **It isn't fast.** Forge took 6.7 seconds on GitHub's machine for each step's loss and gradients, and PEFT 3.4.
- **It doesn't test how forge fills a new adapter.** PEFT started from forge's.

## Do it yourself

With [uv](https://docs.astral.sh/uv/) installed, on Linux or a Mac, from the cloned folder:

```bash
uv run experiments/gpt2_lora.py run
```

That gets the right version of everything, GPT-2 included (548 MB, and PyTorch on top). It used 7.9 GB of memory and took
22 minutes on GitHub's Linux machine, in [this run](https://github.com/devfrankduah/forge/actions/runs/52685897231). The numbers are in
`experiments/gpt2_lora_results.json`, and `python experiments/gpt2_lora.py` prints the tables above from them.
