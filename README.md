# Forge

[![CI](https://github.com/devfrankduah/forge/actions/workflows/ci.yml/badge.svg)](https://github.com/devfrankduah/forge/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-numpy%20only-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

LoRA and DoRA fine-tuning for a small transformer, and a QLoRA-style LoRA layer
over an int8 base, written from scratch in NumPy. All three fine-tune a model by
training a small add-on, an adapter, and leaving the model's own weights alone.
Every forward and backward pass is written by hand. The adapters' gradients are
checked against numerical ones here, and so are the transformer's basic
operations and its attention. The rest was checked in
[glassbox](https://github.com/devfrankduah/glassbox), my transformer in NumPy,
where that code comes from. Forge freezes the transformer, trains adapters on its
attention layers, and checks that the frozen weights never change.

It's for learning and small experiments, like
[whether LoRA forgets less](#does-lora-forget-less). The models are tiny, they run
on a CPU, and Forge can't load a published model's weights.

**Status: complete.** It does what I built it to do. I'll fix bugs, but I'm not
adding features.

"QLoRA-style" because the [QLoRA paper](https://arxiv.org/abs/2305.14314) stores
the frozen weights in 4 bits, in a format it introduces called NF4. Forge keeps
the idea and uses plain 8-bit integers.

The transformer it adapts lives in `forge.backbone`, a copy of glassbox's code
from when forge started in July 2026, so forge runs on its own with nothing to
install but NumPy. glassbox has changed since: it added BPE datasets, linear probes, a KV
cache for grouped-query attention and greedy decoding at temperature 0, and it
now computes the GELU and attention scale constants with `math.sqrt` so that
NumPy 2 keeps float32 activations in float32. forge keeps its copy as it was, so
its experiments' numbers stay reproducible, and under NumPy 2 its forward pass
ends in float64.

## Quick start

Forge needs Python 3.11 or newer and NumPy. Check with
`python3 --version`. The `python3` that comes with Apple's developer tools is
3.9; get a newer one from [python.org](https://www.python.org/downloads/) or
with `brew install python`, then open a new terminal. On Debian and Ubuntu you
also need the `python3-venv` package.

```bash
git clone https://github.com/devfrankduah/forge.git
cd forge
python3 -m venv .venv
source .venv/bin/activate
pip install numpy
python -m forge.demo
```

On Windows, use Command Prompt, with `py` instead of `python3` and
`.venv\Scripts\activate` instead of the `source` line. (PowerShell blocks that
script by default.) Once the virtual environment is active, `python` means the
Python you created it with, and `pip` installs into it. (Homebrew's Python
won't let `pip` install packages outside one.)

The demo pretrains a small model on style A, freezes it, and fine-tunes it on
style B with LoRA. The other commands:

| Command | What it does |
| ------- | ------------ |
| `python -m forge.demo --method dora` | the same demo with DoRA |
| `python -m forge.compare_dora` | compares LoRA and DoRA on one controlled fitting task |
| `python -m forge.web` | serves a local dashboard at http://localhost:8000 (change the port with `--port`) |
| `python tests/test_forge.py` | runs the tests (they run under pytest too, if you have it) |

As a library, from the cloned folder:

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

`python -m forge.demo` pretrains a 104,064-parameter model on short sentences
about cats and dogs, freezes it, and LoRA fine-tunes it on Shakespeare. Four
lines of its output, from one run:

```
training 5120 adapter params out of 104064 (4.9% of the model)
base model (trained on A) sample:  'the mat the cat sat on the mat and the dog r'
LORA-tuned (adapted to B) sample:  'the mind to bat o be on theothat in tishes b'
base weights unchanged by fine-tuning? True
```

The second sample has Shakespeare's letters and few of the words, because the model is
tiny and trains for seconds.

## What it guarantees, and the test behind each claim

The tests are in `tests/test_forge.py`, apart from the comparison with PEFT.

| Claim | Test |
| ----- | ---- |
| The hand-written gradients for LoRA, DoRA and LoRA over an int8 base match finite differences, layer by layer | `test_lora_input_gradient`, `test_lora_adapter_gradients`, `test_dora_gradients`, `test_quantized_lora_gradients_unaffected`, `test_lora_head_gradients`, `test_dora_head_gradients`, `test_gqa_lora_head_gradients` |
| The LoRA and DoRA gradients also match through the whole model, as the optimizer receives them (checked on the adapters of the first layer's attention, one head of them if there are several) | `test_model_adapter_gradients_match_finite_differences` |
| LoRA gives the outputs and gradients that [PEFT](https://github.com/huggingface/peft), Hugging Face's library, gives with the same weights: in one layer, in an attention head, and in a Llama-style model through 20 training steps. DoRA does too, once a term that PEFT leaves out on purpose is left out here ([why](docs/concepts/lora-dora-qlora.md#the-term-peft-leaves-out)) | `tests/against_peft.py`, which CI runs |
| A fresh adapter changes nothing: with LoRA every logit stays bit-identical, and with DoRA it stays the same up to float32 rounding | `test_lora_zero_init_is_noop`, `test_dora_zero_init_is_noop`, `test_fresh_adapters_leave_model_logits_unchanged` |
| Fine-tuning moves only the adapters; every base weight stays bit-identical and in place, so no adapter can use a changed copy of it | `test_finetune_leaves_base_frozen`, `test_dora_finetune_leaves_base_frozen`, `test_gqa_lora_finetune_leaves_base_frozen`, `test_base_unchanged_catches_a_write_and_a_swapped_copy` |
| Fine-tuning lowers the loss, and the perplexity on the text it was tuned on | `test_lora_finetune_reduces_loss`, `test_dora_finetune_reduces_loss`, `test_perplexity_lower_after_adapting` |
| A merged adapter gives the same outputs as the frozen layer plus the adapter | `test_lora_merged_weight_matches_forward`, `test_dora_merged_matches_forward`, `test_merged_adapter_head_matches_unmerged` |
| DoRA's magnitude vector is the length of each merged weight column | `test_dora_magnitude_times_direction_rebuilds_weight` |
| On compare_dora's task, fitting one linear map at the same rank and number of steps, DoRA ends at about half LoRA's mean squared error (0.33 vs 0.63, each pinned to within 0.01) | `test_dora_beats_lora_on_the_compare_task` |
| int8 storage is about 4x smaller, and every weight comes back within half a quantization step | `test_quantization_saves_memory`, `test_int8_error_within_half_a_step` |
| Adapters learn over an int8 base exactly as over a float copy of the dequantized weights, and can absorb part of the rounding error | `test_quantized_lora_gradients_unaffected`, `test_qlora_adapters_reduce_quantization_error` |
| The parameter count includes every base parameter, not just attention | `test_param_count_total_is_complete` |
| The demo trains 5,120 of its 104,064 parameters (4.9%) and prints that every base weight is unchanged, as quoted above | `test_demo_prints_the_counts_and_frozen_check_the_readme_quotes` |
| Saved adapters reload exactly, on multi-head and grouped-query models | `test_adapter_save_load_roundtrip`, `test_dora_adapter_save_load_roundtrip`, `test_gqa_adapter_save_load_restores_outputs`, `test_random_adapters_come_back_bit_for_bit` |
| An adapter file that doesn't fit the model is refused, and the model keeps the adapters it had. That includes one made with another `alpha` | `test_an_adapter_file_loads_whole_or_not_at_all`, `test_an_adapter_file_for_another_alpha_is_refused` |
| Loading an adapter file never runs code in it: pickled data is refused | `test_load_adapters_refuses_pickled_data` |
| The dashboard's "base" output, made by zeroing the adapters, is the real base output | `test_zeroing_adapters_recovers_base_output` |
| The behavior-shift experiment's intervals are correct Wilson intervals, its sampled rates agree with exact probabilities, and every run starts from the same base | `test_wilson_interval_matches_closed_forms`, `test_sampled_rate_agrees_with_exact_probability`, `test_behavior_shift_starts_every_run_from_the_same_base` |
| Replay draws its share of windows from the old data, and with no replay training draws exactly what it did before | `test_replay_draws_that_share_of_windows_from_the_old_data`, `test_no_replay_draws_the_same_windows_as_before` |
| The forgetting study fine-tunes a copy, keeps the adapter scale fixed across ranks, passes the replay share through, replays the base text with every fact sentence taken out in the clean condition, runs ten seeds, and reports each seed, their mean and the spread between them | `test_forgetting_study_shapes_ranks_and_table` |
| The results in the two-page summary are the ones in the full tables | `test_forgetting_summary_matches_the_tables` |
| Seeds are compared with an exact one-sided permutation test | `test_permutation_p_value_counts_splits_over_seeds` |
| On two open language models, the spread between seeds is called wider than one run's interval only by the rule in the plan, and the page's tables are the ones the saved results give | `test_seed_spread_rule_tells_seeds_from_sampling`, `test_seed_spread_pilot_picks_the_rate_that_shows_the_change`, `test_seed_spread_page_matches_the_results` |

The gradient tests require a relative error under 1e-4. Measured at the layer
level, the hand-written and numerical gradients agree to between 2e-11 and
1e-7, and through the whole model to within 4e-6.

## How it works

LoRA leaves a weight matrix `W` frozen and trains two thin matrices beside it:

```
y = x @ W  +  (x @ A @ B) * (alpha / r)
```

`B` starts at zero, so the adapted model starts out identical to the base.
DoRA applies the same update but then rescales each weight column to a
separately trained length. QLoRA stores the frozen `W` in low precision (4-bit
NF4 in the paper, int8 here), which is safe because training never needs the
base's gradient, only its value.

[docs/concepts/lora-dora-qlora.md](docs/concepts/lora-dora-qlora.md) explains
all three in plain language, including how quantization works from scratch.

## Does LoRA forget less?

`python -m forge.behavior_shift` pretrains a small model on text where "my
pet is a " is always followed by "kiwi", then fine-tunes copies on unrelated
text, with LoRA and with every weight. Every fine-tune erased the behavior
within 50 steps, from 199 in 200 samples to none, on all three seeds. LoRA
held on for more steps because it learned the new text more slowly. At about
the same loss on the new text it kept no more of the behavior, and its loss on
the original text had risen more (that loss is from seed 0 only). Rates come with 95% Wilson
intervals, and the seed-to-seed spread near the breaking point is far wider
than any one interval. [docs/behavior-shift.md](docs/behavior-shift.md) has
the tables and what the experiment can't tell you.

`python -m forge.forgetting --study replay` repeats it with some of the old
text replayed. `--study clean-replay` takes the fact out of the replayed text,
and `--study rank` tries LoRA rank 1, 4 and 16. Each runs ten seeds. Drawing 5%
of the training windows from the old text brought the behavior back after full
fine-tuning had erased it, to a mean of 176 in 200 by step 200, but the same
replay gave LoRA a mean of 31.
That recovery was the replay teaching the fact again: with the fact taken
out of the replayed text, full fine-tuning got nothing back on any seed,
and LoRA at 20% replay got back about a ninth of what it got with the fact.
Higher ranks learned faster and forgot sooner, and at about the same loss on
the new text no rank kept the behavior. [docs/forgetting.md](docs/forgetting.md)
has the tables, permutation tests across seeds, the seed spread (up to 89
points, against Wilson half-widths of at most 7) and the limits.
[docs/forgetting-summary.md](docs/forgetting-summary.md) says it in two pages.

The seeds disagree as much on real models. [docs/seed-spread.md](docs/seed-spread.md) repeats
the setup on SmolLM2-360M and Qwen3-0.6B, ten seeds each: after the same 50 steps with LoRA, one
SmolLM2 run said "kiwi" 18 times in 200 and another said it 196 times.

## Files

| File | What it does |
| ---- | ------------ |
| `forge/lora.py` | `LoRALinear`: one frozen linear layer with a LoRA adapter, its backward pass and `merged_weight` |
| `forge/dora.py` | `DoRALinear`, plus `dora_compose` and `dora_grads`, which the attention head reuses |
| `forge/quant.py` | per-column int8 quantization and `QuantizedLoRALinear`, a LoRA layer over an int8 base |
| `forge/adapt.py` | the attention adapters (`LoRAHead`, `DoRAHead`, `LoRAGroupedQueryAttention`), `apply_lora`, `lora_params_and_grads`, `count_params`, and `snapshot_base` with `base_unchanged` for the frozen check |
| `forge/adapters.py` | `save_adapters`, `load_adapters`, `adapter_nbytes` and `perplexity` |
| `forge/demo.py`, `forge/compare_dora.py`, `forge/web.py` | the demo, the LoRA vs DoRA comparison and the dashboard |
| `forge/behavior_shift.py` | the experiment on whether fine-tuning on unrelated text undoes a learned behavior |
| `forge/forgetting.py` | the same experiment with old data replayed, with and without the fact in it, and with LoRA rank 1, 4 and 16 |
| `forge/backbone/` | the transformer: multi-head and grouped-query attention, RoPE, LayerNorm and RMSNorm, GELU and SwiGLU, Adam, a character dataset and a gradient checker |
| `docs/concepts/lora-dora-qlora.md` | LoRA, DoRA and QLoRA in plain language, with quantization from scratch |
| `docs/behavior-shift.md` | the behavior-shift experiment's tables and limits |
| `docs/forgetting.md` | the replay and rank experiment's tables, permutation tests and limits |
| `docs/forgetting-summary.md` | what both experiments found, in two pages |
| `docs/seed-spread.md` | whether the seed matters as much on two open language models: the plan and what came out |
| `experiments/seed_spread.py`, `experiments/seed_spread_results.json` | the code for that, which needs a GPU, and its results |
| `tests/test_forge.py` | the tests the claims table names, and more; runs with or without pytest |
| `tests/against_peft.py` | compares LoRA and DoRA with PEFT |

## Limitations

- **Tiny, character-level and CPU-only.** It's built to show the mechanism
  at toy scale. The demo trains 4.9% of its parameters because rank 4 isn't
  small next to a width of 64. An adapter grows with the width and a weight
  matrix with its square, so on a large model the fraction is far smaller.
- **Adapters go on attention's query and value projections only**, the LoRA
  paper's main recipe. The MLP layers aren't adapted.
- **DoRA isn't implemented for grouped-query attention.** `apply_lora` raises
  `NotImplementedError` for `method="dora"` on a GQA backbone.
- **int8, not 4-bit, and one layer.** QLoRA itself uses the 4-bit NF4 format.
  Forge's int8 base is in `QuantizedLoRALinear`, a layer on its own, and
  `apply_lora` doesn't put it in the transformer. It also turns the whole base
  matrix back into floats on every forward and backward pass, so it saves memory
  while the weights sit idle, not during the multiply.
- **The DoRA comparison is one task and one seed.** It shows the magnitude
  vector being used, not that DoRA beats LoRA in general.
- **The two styles share one character vocabulary**, so token ids line up
  between them.

## Related repos

- [glassbox](https://github.com/devfrankduah/glassbox): the transformer that
  `forge/backbone/` is a copy of, with the derivations, a KV cache write-up and
  linear probes.
- [cleave](https://github.com/devfrankduah/cleave): a byte-level BPE tokenizer
  in plain Python. forge works on characters; glassbox can use cleave's tokens.
- [winnow](https://github.com/devfrankduah/winnow): an MCP server that turns
  documents into compact Markdown and scans them for prompt injection. It also
  keeps the MCP tool definitions you approve and shows what changed in them. It
  shares no code with forge.

## License

MIT. See [LICENSE](LICENSE).
