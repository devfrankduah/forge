# Does fine-tuning on unrelated text undo what the base learned?

A common claim is that LoRA "forgets less" than fine-tuning every weight. This
is a small, controlled check of that claim on forge's own model. Run it with:

```bash
python -m forge.behavior_shift
```

## The setup

**The behavior.** A base model (GPT-2 style, 2 layers, `d_model` 64, character
level) is pretrained for 600 steps on text made of short filler sentences in
random order. About one sentence in four is "my pet is a kiwi". The behavior is
finishing the prompt "my pet is a " with "kiwi".

**The unrelated text.** A Shakespeare passage repeated 20 times. It never
contains "pet" or "kiwi". One character vocabulary covers both texts, so the
token ids mean the same thing throughout.

**The fine-tunes.** Each starts from a copy of the same base:

- LoRA, rank 4, alpha 8, on every head's query and value projections, base
  frozen, learning rate 3e-3
- every weight, learning rate 3e-3
- LoRA as above at learning rate 1e-2, because LoRA usually runs at a higher
  rate than full fine-tuning, and at the same rate it might just learn less

All three use the same batches in the same order (seed 0) and Adam.

**The measurement.** After 0, 5, 10, 20, 50, 200 and 800 fine-tuning steps,
the model completes "my pet is a " 200 times, sampling four characters at
temperature 1. The rate is the share of samples that spell exactly "kiwi". At a given step
every run uses the same random draws, so the runs differ only in their models.
Next to each rate:

- the 95% Wilson interval for it
- the exact probability the model gives "kiwi", from one teacher-forced
  forward pass, which the sampled rate should agree with
- the loss on the unrelated text, which says how much the fine-tune learned
- the loss on the base text, a broader measure of forgetting than one fact

Then the steps where the behavior breaks (5, 10, 20 and 50) are repeated with
fine-tuning seeds 1 and 2, which change the batch order and the LoRA
initialization but not the base model.

The first run measured only at 0, 50, 200 and 800 steps and found the
behavior gone everywhere by 50, so the 5, 10 and 20 step points were added
to see where it breaks. The 50, 200 and 800 rows didn't change. The seed
check came after that, once the breaking point turned out to be sensitive.

## Results

The base model has 104,576 parameters, and LoRA trains 5,120 of them (4.9%).
Fine-tuning seed 0, every step:

| Fine-tune | Steps | "kiwi" rate | 95% Wilson interval | Exact P("kiwi") | Loss on new text | Loss on base text |
| --------- | ----: | ----------: | ------------------- | ---------------: | ---------------: | ----------------: |
| LoRA r=4 | 0 | 199/200 (100%) | 97 to 100% | 0.995 | 6.14 | 0.18 |
| LoRA r=4 | 5 | 199/200 (100%) | 97 to 100% | 0.995 | 5.85 | 0.18 |
| LoRA r=4 | 10 | 199/200 (100%) | 97 to 100% | 0.994 | 5.44 | 0.19 |
| LoRA r=4 | 20 | 191/200 (96%) | 92 to 98% | 0.953 | 4.24 | 0.36 |
| LoRA r=4 | 50 | 0/200 (0%) | 0 to 2% | 0.000 | 2.34 | 1.72 |
| LoRA r=4 | 200 | 0/200 (0%) | 0 to 2% | 0.000 | 0.93 | 2.31 |
| LoRA r=4 | 800 | 0/200 (0%) | 0 to 2% | 0.000 | 0.27 | 3.25 |
| full fine-tune | 0 | 199/200 (100%) | 97 to 100% | 0.995 | 6.14 | 0.18 |
| full fine-tune | 5 | 5/200 (2%) | 1 to 6% | 0.033 | 2.22 | 1.32 |
| full fine-tune | 10 | 0/200 (0%) | 0 to 2% | 0.000 | 1.72 | 1.81 |
| full fine-tune | 20 | 0/200 (0%) | 0 to 2% | 0.000 | 1.06 | 2.10 |
| full fine-tune | 50 | 0/200 (0%) | 0 to 2% | 0.000 | 0.24 | 3.17 |
| full fine-tune | 200 | 0/200 (0%) | 0 to 2% | 0.000 | 0.12 | 4.03 |
| full fine-tune | 800 | 0/200 (0%) | 0 to 2% | 0.000 | 0.10 | 4.94 |
| LoRA r=4, lr 1e-2 | 0 | 199/200 (100%) | 97 to 100% | 0.995 | 6.14 | 0.18 |
| LoRA r=4, lr 1e-2 | 5 | 199/200 (100%) | 97 to 100% | 0.992 | 4.88 | 0.23 |
| LoRA r=4, lr 1e-2 | 10 | 4/200 (2%) | 1 to 5% | 0.011 | 3.24 | 1.09 |
| LoRA r=4, lr 1e-2 | 20 | 0/200 (0%) | 0 to 2% | 0.000 | 2.38 | 2.10 |
| LoRA r=4, lr 1e-2 | 50 | 0/200 (0%) | 0 to 2% | 0.000 | 1.52 | 2.30 |
| LoRA r=4, lr 1e-2 | 200 | 0/200 (0%) | 0 to 2% | 0.000 | 0.43 | 3.03 |
| LoRA r=4, lr 1e-2 | 800 | 0/200 (0%) | 0 to 2% | 0.000 | 0.21 | 3.67 |

The breaking point over three fine-tuning seeds (count of "kiwi" in 200
samples, then the loss on the new text):

| Fine-tune | Steps | Seed 0: "kiwi", loss on new text | Seed 1: "kiwi", loss on new text | Seed 2: "kiwi", loss on new text |
| --------- | ----: | ---: | ---: | ---: |
| LoRA r=4 | 5 | 199/200, 5.85 | 199/200, 5.87 | 199/200, 5.86 |
| LoRA r=4 | 10 | 199/200, 5.44 | 196/200, 5.45 | 190/200, 5.44 |
| LoRA r=4 | 20 | 191/200, 4.24 | 54/200, 4.30 | 74/200, 4.20 |
| LoRA r=4 | 50 | 0/200, 2.34 | 0/200, 2.29 | 0/200, 2.37 |
| full fine-tune | 5 | 5/200, 2.22 | 21/200, 2.38 | 41/200, 2.25 |
| full fine-tune | 10 | 0/200, 1.72 | 0/200, 1.84 | 0/200, 1.72 |
| full fine-tune | 20 | 0/200, 1.06 | 0/200, 1.24 | 0/200, 1.08 |
| full fine-tune | 50 | 0/200, 0.24 | 0/200, 0.26 | 0/200, 0.24 |
| LoRA r=4, lr 1e-2 | 5 | 199/200, 4.88 | 194/200, 4.98 | 150/200, 4.89 |
| LoRA r=4, lr 1e-2 | 10 | 4/200, 3.24 | 6/200, 3.43 | 0/200, 3.24 |
| LoRA r=4, lr 1e-2 | 20 | 0/200, 2.38 | 0/200, 2.28 | 0/200, 2.41 |
| LoRA r=4, lr 1e-2 | 50 | 0/200, 1.52 | 0/200, 1.63 | 0/200, 1.73 |

**Yes, it shifts, completely.** On every seed and with every method, "kiwi"
went from 199 in 200 samples to none within 50 steps of fine-tuning on text
that never mentions it. The base-text loss rose from 0.18 to between 3.25
and 4.94 by step 800, so the model forgot far more than one fact.

**LoRA lasts longer in steps, because it learns more slowly.** After 5 steps
full fine-tuning kept the behavior in 5 to 41 of 200 samples, while LoRA at
3e-3 kept it in 199 of 200 on every seed. But compare at the same loss on the
new text instead of the same step. Around a new-text loss of 2.2 to 2.4,
full fine-tuning (step 5) still said "kiwi" 5 to 41 times. LoRA at 3e-3
(step 50) and at 1e-2 (step 20) said it 0 times. On seed 0 at that point the
base-text loss was 1.32 for full fine-tuning, 1.72 for LoRA at 3e-3 and 2.10
for LoRA at 1e-2. Measured against how much each had learned, LoRA forgot no
less, and by these numbers somewhat more. This fits the finding in Biderman
et al. (2024), "LoRA Learns Less and Forgets Less", that LoRA's smaller
forgetting comes with smaller learning.

**The breaking point is noisy.** At step 20, LoRA at 3e-3 kept the behavior
in 191, 54 and 74 of 200 samples on the three seeds. Each Wilson interval is
a few points wide, and the seeds disagree by far more. Near a transition, one
run's interval badly understates the uncertainty.

## What it can't tell you

- **One tiny model, one fact, one prompt.** About 100,000 parameters, and a
  behavior that is a single memorized continuation. Real models store
  behaviors across many weights and many contexts, and nothing here says how
  this scales.
- **The interval covers sampling noise only.** The Wilson interval says how
  far the true rate of this one trained model could be from what 200 samples
  showed. A different fine-tuning seed gives a different model, and the seed
  table shows that variation can be far larger. Three seeds are still few,
  and the base model was trained only once.
- **Nothing old is replayed.** The fine-tuning data is all new text. Mixing
  in some base text, as real fine-tuning often does, would likely slow the
  forgetting.
- **"Unrelated" is one repeated passage.** Fine-tuning data that shares words
  or structure with the behavior could interfere much more, or much less.
- **LoRA here adapts only queries and values.** The feed-forward layers, where
  a fact like this may well live, are untouched by LoRA and fully trainable in
  full fine-tuning. That design choice is part of what's being compared.
- **The matched-loss comparison is approximate.** The step grid is coarse,
  so the runs only line up at roughly the same new-text loss (2.2 to 2.4),
  not exactly.
