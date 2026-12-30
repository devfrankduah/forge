# What forge doesn't do

- **Tiny, character-level and CPU-only.** It's built to show the mechanism
  at toy scale. The demo trains 4.9% of its parameters because rank 4 isn't
  small next to a width of 64. An adapter grows with the width and a weight
  matrix with its square, so on a large model the fraction is far smaller. [One
  experiment](gpt2.md) uses the real GPT-2, where it's 0.8%.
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

"QLoRA-style" because the [QLoRA paper](https://arxiv.org/abs/2305.14314) stores
the frozen weights in 4 bits, in a format it introduces called NF4. Forge keeps
the idea and uses plain 8-bit integers.
