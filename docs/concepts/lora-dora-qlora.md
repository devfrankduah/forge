# LoRA, DoRA and QLoRA

## The problem they solve

Fine-tuning a model normally means training every weight. That costs more
memory than the model itself: Adam keeps two running averages for each weight,
so training holds the weights, their gradients and those two averages. That's
four numbers per weight, and a 7-billion-parameter model has 7 billion weights.

All three methods on this page shrink that cost the same way. They freeze the
original weights and train something much smaller next to them.

## LoRA

Take one weight matrix `W`, shaped `(in, out)`. Leave it alone. Next to it,
train two thin matrices, `A` shaped `(in, r)` and `B` shaped `(r, out)`, where
the rank `r` is small, say 4 or 8:

    y = x @ W  +  (x @ A @ B) * (alpha / r)

`A @ B` has the same shape as `W`, so it's a correction to `W`. But it's built
from far fewer numbers. With `in = out = 512` and `r = 8`, `W` has 262,144
numbers and `A` plus `B` have 8,192, about 3%.

This works because the change a task needs tends to be simple even when the
weights aren't. Hu et al. (2021), who introduced LoRA, found that very low
ranks were enough to adapt GPT-3.

**B starts at zero.** Then `A @ B` is zero and the adapted model is exactly the
base model at step 0, so training starts from what the model already knows.
`A` can't start at zero as well. The gradient for `A` is multiplied by `B` and
the gradient for `B` is multiplied by `x @ A`, so if both were zero neither
would ever move.

**The `alpha / r` factor** keeps the size of the update roughly steady when you
change the rank, so you don't have to retune the learning rate each time.

**Merging.** After training, `W + (alpha / r) * A @ B` is just another matrix
of the same shape. Fold it into `W` and the model runs exactly as fast as it
did before adapting.

In forge, `forge/lora.py` holds the single-layer version and `forge/adapt.py`
puts adapters on the query and value projections of every attention head, the
choice the LoRA paper made. On the demo model that trains 5,120 of 104,064
parameters (4.9%).

## DoRA

Every column of a weight matrix has a length and a direction. LoRA's update
changes both at once. DoRA (Liu et al., 2024) separates them:

    V  = W + (alpha / r) * A @ B          LoRA's update, as before
    W' = m * V / ||V||                    rescale each column of V to length m

`||V||` is the length of each column of `V`, and `m` is a vector with one
trainable length per column. Dividing by `||V||` keeps only the direction;
multiplying by `m` sets the length. At the start `B` is zero and `m` is set to
the columns' lengths in `W`, so `W'` equals `W` and DoRA, like LoRA, starts as
the base model.

Why bother: the DoRA paper compared how full fine-tuning and LoRA change
weights, found they change length and direction in different patterns, and
showed that training the two separately brings LoRA closer to full
fine-tuning. The price is one extra number per output column.

The backward pass is where DoRA gets harder. Changing one entry of a column
changes that column's length, and the length divides every entry in the
column, so each entry's gradient depends on the whole column. That's the extra
`- V * c / n^2` term in `dora_grads` in `forge/dora.py`.

### The term PEFT leaves out

PEFT, Hugging Face's library for these methods, treats `||V||` as a constant
when it works out the gradient. The DoRA paper suggests that in section 4.3,
because it saves memory. forge keeps the term unless you ask for PEFT's way:

```python
apply_lora(model, rank=4, alpha=8.0, method="dora", detach_norm=True)
```

PyTorch users say "detach" when a value is used but gets no gradient, and here
that's the norm. With the same weights both ways give the same output and the
same gradient for `m`, and different ones for `A` and `B`. (Training starts with
`B` at zero. Then `A`'s gradient is zero both ways.)

`tests/against_peft.py` measures it on one random layer, 24 by 16 with rank 4.
The cosine between the two gradients, which is 1 when they point the same way,
is 0.985 for `A` and 0.921 for `B`. With `detach_norm` forge has PEFT's outputs and
gradients in that layer, in an attention head, and in a Llama-style model with one
head, and that model's adapters are the same after 20 training steps. Without it, forge matches what PyTorch works out for the
whole formula. LoRA has no such term. There, forge and PEFT agree on everything
the script compares.

I haven't measured which of the two trains better.

`python -m forge.compare_dora` fits LoRA and DoRA to the same target with the
same rank and step budget. DoRA ends at 0.33 mean squared error and LoRA at
0.63. That's one small task and one seed, enough to show the extra knob gets
used but not enough to rank the methods in general.

## Quantization, from zero

A float32 number takes 4 bytes. An int8 takes 1 byte, but it can only hold
whole numbers from -128 to 127. Quantizing a weight matrix means storing it as
int8s plus a little extra information to get the floats back.

forge does it one column at a time:

1. Find the largest absolute value in the column and divide it by 127. That's
   the column's `scale`: the gap between neighbouring levels.
2. Divide every weight in the column by `scale` and round to the nearest whole
   number. The results fall between -127 and 127, so they fit in an int8.
3. To use the weights, multiply back: `w_hat = q * scale`.

A worked column: `[0.5, -1.27, 0.031]`. The largest absolute value is 1.27, so
`scale = 0.01`. Dividing gives `50, -127, 3.1`, which round to `50, -127, 3`.
Multiplying back gives `0.5, -1.27, 0.03`. Only the last weight moved, by
0.001.

Rounding to the nearest level can be off by at most half a level, so every
weight comes back within `scale / 2` of where it started. That's a hard limit,
not an average.

Each column gets its own scale because one very large weight sets the scale
for everything that shares it. With a scale per column, an outlier only
coarsens its own column.

The saving on a 256 by 256 matrix: 262,144 bytes as float32, against 65,536
bytes of int8 plus 256 four-byte scales, 66,560 bytes in all. That's 3.9 times
smaller.

## QLoRA

The frozen base is most of the memory in a LoRA fine-tune. QLoRA (Dettmers et
al., 2023) stores it quantized and trains the adapters at full precision. The
paper uses a 4-bit format called NF4 and fine-tuned a 65-billion-parameter
model on one 48 GB GPU. forge uses int8 because the arithmetic is easier to
follow; the idea is the same.

It works because the base is frozen. Training never needs the base's
gradient, only its value in the forward pass, so forge rebuilds the float
weights from the int8s whenever it multiplies by them. The adapters' gradients
don't depend on how that constant is stored.

The adapters also see the rounded base during training, so they can learn
part of the rounding error back. Fitting a rank-4 adapter to the full-precision
layer's outputs cuts the int8 layer's error by 40 to 50% in the test's setup.

## How the tests check all this

The gradients are written by hand, so the tests compare each one against a
numerical gradient: nudge one number up and down by a tiny amount and measure
how the loss moves. The tests require the two to agree to a relative error of
1e-4; measured at the layer level, they agree to between 2e-11 and 1e-7.

Checking each layer on its own isn't enough. With the gradients for `Aq` and
`Av` swapped in the list handed to the optimizer, every per-layer check still
passes, and so does every test that only watches the loss go down.
`test_model_adapter_gradients_match_finite_differences` checks the gradients
the optimizer actually receives, taken through the whole model, and catches
the swap.

`tests/against_peft.py` checks the outputs and gradients another way, against
PEFT.

| Property | Test in `tests/test_forge.py` |
| -------- | ----------------------------- |
| A fresh LoRA adapter leaves every logit unchanged, and a fresh DoRA one up to float32 rounding | `test_fresh_adapters_leave_model_logits_unchanged` |
| A merged layer matches base plus adapter | `test_lora_merged_weight_matches_forward`, `test_merged_adapter_head_matches_unmerged` |
| DoRA's `m` is each merged column's length, as long as it's positive and the column isn't close to zero | `test_dora_magnitude_times_direction_rebuilds_weight` |
| int8 error is at most half a step | `test_int8_error_within_half_a_step` |
| Adapters over an int8 base learn the same way as over a float one | `test_quantized_lora_gradients_unaffected` |
| Adapters over an int8 base absorb rounding error | `test_qlora_adapters_reduce_quantization_error` |
| Gradients match finite differences, through the whole model | `test_model_adapter_gradients_match_finite_differences` |

Run them with `python -m pytest tests/ -q`.
