# What's in the repository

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
| `docs/gpt2.md` | LoRA on the real GPT-2, with the same loss as PEFT at every step |
| `experiments/gpt2_lora.py`, `experiments/gpt2_lora_results.json` | the code for that and its results. `.github/workflows/gpt2.yml` runs it on GitHub |
| `tests/test_forge.py` | the tests [the claims table](tests.md) names, and more; runs with or without pytest |
| `tests/against_peft.py` | compares LoRA and DoRA with PEFT |

## The transformer in forge/backbone

The transformer it adapts lives in `forge.backbone`, a copy of glassbox's code
from when forge started in July 2026, so forge runs on its own with nothing to
install but NumPy. glassbox has changed since: it added BPE datasets, linear probes, a KV
cache for grouped-query attention and greedy decoding at temperature 0, and it
now computes the GELU and attention scale constants with `math.sqrt` so that
NumPy 2 keeps float32 activations in float32. forge keeps its copy as it was, so
its experiments' numbers stay reproducible, and under NumPy 2 its forward pass
ends in float64.
