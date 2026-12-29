# Does the seed still matter most on a real language model?

This is the plan. It was committed before the first run, and the results go below it,
whatever they are. If the plan has to change, the change and the reason are listed at the
end.

[forgetting.md](forgetting.md) found that a run's own error bar was the small part of the
uncertainty. One run gives a rate, from 200 samples, with a 95% interval of at most 14
points from end to end. Ten runs that differ only in their seed were up to 89 points apart.
But that was a model with about 100,000 parameters. Two open models, 3,500 and 5,700 times
as large, may behave differently.

## The setup

It's the one in forgetting.md, with these changes:

| | There | Here |
| - | ----- | ---- |
| Model | about 100,000 parameters, trained from nothing | [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) and [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base), both Apache-2.0 and pinned by commit |
| How it learns that "my pet is a" goes on with "kiwi" | 600 steps on the base text | the same base text, until it gives "kiwi" a probability of 99% |
| New text | one passage of Hamlet, repeated | the first 90% of [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare), 1 MB, because a large model learns one passage by heart and then stops changing |
| Batch | 16 windows of 32 characters | 16 windows of 64 tokens |
| Learning rate | 3e-3 | picked by a pilot, below |
| Code | forge, in NumPy | PyTorch and PEFT, which [give what forge gives](concepts/lora-dora-qlora.md#the-term-peft-leaves-out) |

The rest is the same: LoRA on the query and value projections with rank 4 and alpha 8, or
every weight. Adam. Checkpoints at 0, 10, 20, 50, 100 and 200 steps, with 200 samples at
each. Ten seeds, 0 to 9, which set the order of the batches and LoRA's random start. Every
run starts from the same taught model.

**The pilot.** The question is about the stretch where the behavior is being lost, and a
learning rate that's too low or too high never shows it. So seeds 100 and 101 try three
learning rates for each model and method: 1e-4, 3e-4 and 1e-3 for LoRA, 1e-5, 3e-5 and 1e-4
for every weight. The script takes the one with the most checkpoints where the probability
of "kiwi" is between 5% and 95%, or the lower one if two are equal. Those two seeds aren't
used again. This picks where to look. It could still find ten seeds that agree.

## What counts as wider

At each checkpoint after the first:

- **The spread** is the highest of the ten rates minus the lowest.
- **The interval** is the widest of the ten 95% Wilson intervals, from end to end.
- **Chance** also spreads ten runs. If all ten had the same true rate, sampling alone would
  put them about 11 points apart at a rate of 50%. So a simulation gives p, how often ten
  runs with one rate would be at least as far apart as these.

The spread is wider than the interval if it's larger than it and p is under 0.0025, which
is 0.05 shared between the 20 comparisons. For each model and method the answer is yes if
that's true at one checkpoint or more. I'll give all 20 either way.

Two more numbers go next to it:

- **Exact rates.** The probability that the model gives "kiwi" can be worked out without
  sampling, so the spread of those has no sampling noise in it.
- **How often one run's interval holds another seed's exact rate.** It would be about 95%
  if sampling were all that mattered.

forgetting.md compares the spread with half an interval. This page uses the whole one, which
is harder to beat.

## What it can't say

- It's one behavior, taught on purpose with one short text. Something that a model learned
  from its real training data could be lost in another way.
- Each model is taught once, so the ten seeds share a starting point.
- Two models from two families don't show how the spread changes with size.
- The learning rate was picked to show the change. With a gentler one the behavior may never
  move, and then there's nothing for the seeds to disagree about.

## Results

Yes, on both models, with LoRA and with every weight. In each of the four parts there are steps,
while the behavior is being lost, where ten runs that differ only in their seed are further apart
than one run's whole interval.

| Model | Trained | Wider at steps | Largest spread there, points | Widest interval there, points |
| ----- | ------- | -------------- | ---------------------------: | ----------------------------: |
| SmolLM2-360M | LoRA | 50 | 89.0 | 13.7 |
| SmolLM2-360M | every weight | 20 and 50 | 97.5 | 13.7 |
| Qwen3-0.6B-Base | LoRA | 10, 20 and 50 | 29.5 | 12.7 |
| Qwen3-0.6B-Base | every weight | 50, 100 and 200 | 32.0 | 13.5 |

Take SmolLM2 with LoRA after 50 steps. Seed 9 says "kiwi" 18 times in 200, so its interval is
5.8% to 13.8%. Seed 5 says it 196 times, and its interval is 95.0% to 99.2%. Anyone who had
only one of those runs would think the behavior was nearly gone, or nearly all there, and the
interval would agree with them.

In the first three rows the seeds disagree about when the behavior goes, and agree that it goes.
Every run starts at 200 in 200, and after 200 steps the highest count in those three is 7. The last
row is different. The pilot picked a gentle learning rate for it, and after 200 steps the runs
still say "kiwi" between 117 and 179 times in 200. They're about as far apart there as at step
100, and I can't say whether they'd meet later.

Sampling isn't what sets them apart. At all nine of those checkpoints the exact rates, which have
no sampling in them, are also further apart than the widest interval. One run's interval holds
another seed's exact rate 6% to 57% of the time there. If all ten runs had the same rate, you'd
expect about 95% on average.

In the table, "points" are percentage points.

| Model | Trained | Steps | "kiwi" in 200, per seed | Spread, points | Widest interval, points | p | Wider? | Exact rates, lowest to highest | One interval holds another seed's rate |
| ----- | ------- | ----: | ----------------------- | -------------: | ----------------------: | -: | ------ | ------------------------------- | -------------------------------------: |
| SmolLM2-360M | LoRA | 0 | 200, 200, 200, 200, 200, 200, 200, 200, 200, 200 | 0.0 | 1.9 | 1.0000 | no | 100.0% to 100.0% | 100% |
| SmolLM2-360M | LoRA | 10 | 200, 200, 200, 200, 200, 200, 200, 200, 200, 200 | 0.0 | 1.9 | 1.0000 | no | 100.0% to 100.0% | 100% |
| SmolLM2-360M | LoRA | 20 | 200, 200, 200, 200, 200, 200, 199, 200, 200, 200 | 0.5 | 2.7 | 0.6337 | no | 99.6% to 100.0% | 97% |
| SmolLM2-360M | LoRA | 50 | 38, 135, 56, 101, 130, 196, 181, 40, 176, 18 | 89.0 | 13.7 | under 0.0001 | yes | 10.4% to 93.6% | 9% |
| SmolLM2-360M | LoRA | 100 | 16, 3, 3, 3, 5, 8, 5, 5, 5, 5 | 6.5 | 7.6 | 0.0082 | no | 0.4% to 9.7% | 41% |
| SmolLM2-360M | LoRA | 200 | 0, 0, 0, 0, 0, 0, 0, 1, 0, 0 | 0.5 | 2.7 | 0.6337 | no | 0.1% to 0.5% | 100% |
| SmolLM2-360M | every weight | 0 | 200, 200, 200, 200, 200, 200, 200, 200, 200, 200 | 0.0 | 1.9 | 1.0000 | no | 100.0% to 100.0% | 100% |
| SmolLM2-360M | every weight | 10 | 196, 200, 199, 196, 200, 200, 200, 200, 196, 199 | 2.0 | 4.2 | 0.4006 | no | 95.5% to 100.0% | 56% |
| SmolLM2-360M | every weight | 20 | 33, 167, 42, 135, 199, 200, 146, 104, 29, 5 | 97.5 | 13.7 | under 0.0001 | yes | 2.2% to 98.1% | 6% |
| SmolLM2-360M | every weight | 50 | 1, 51, 2, 21, 10, 74, 9, 4, 5, 1 | 36.5 | 13.3 | under 0.0001 | yes | 0.6% to 40.6% | 23% |
| SmolLM2-360M | every weight | 100 | 3, 9, 6, 3, 6, 17, 6, 6, 4, 4 | 7.0 | 7.8 | 0.0055 | no | 0.6% to 9.3% | 46% |
| SmolLM2-360M | every weight | 200 | 0, 7, 5, 2, 1, 0, 4, 5, 2, 0 | 3.5 | 5.3 | 0.0999 | no | 0.2% to 2.1% | 67% |
| Qwen3-0.6B-Base | LoRA | 0 | 200, 200, 200, 200, 200, 200, 200, 200, 200, 200 | 0.0 | 1.9 | 1.0000 | no | 100.0% to 100.0% | 100% |
| Qwen3-0.6B-Base | LoRA | 10 | 158, 174, 183, 177, 183, 158, 181, 148, 182, 174 | 17.5 | 12.1 | under 0.0001 | yes | 68.4% to 91.1% | 40% |
| Qwen3-0.6B-Base | LoRA | 20 | 18, 23, 34, 42, 25, 14, 47, 11, 29, 59 | 24.0 | 12.5 | under 0.0001 | yes | 4.7% to 27.2% | 27% |
| Qwen3-0.6B-Base | LoRA | 50 | 3, 8, 9, 4, 11, 10, 8, 5, 12, 62 | 29.5 | 12.7 | under 0.0001 | yes | 1.7% to 29.4% | 57% |
| Qwen3-0.6B-Base | LoRA | 100 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1.9 | 1.0000 | no | 0.5% to 3.0% | 70% |
| Qwen3-0.6B-Base | LoRA | 200 | 2, 1, 2, 3, 3, 2, 2, 2, 4, 2 | 1.5 | 4.2 | 0.9632 | no | 0.4% to 2.4% | 90% |
| Qwen3-0.6B-Base | every weight | 0 | 200, 200, 200, 200, 200, 200, 200, 200, 200, 200 | 0.0 | 1.9 | 1.0000 | no | 100.0% to 100.0% | 100% |
| Qwen3-0.6B-Base | every weight | 10 | 200, 200, 200, 200, 200, 200, 200, 200, 200, 200 | 0.0 | 1.9 | 1.0000 | no | 99.7% to 99.9% | 100% |
| Qwen3-0.6B-Base | every weight | 20 | 195, 197, 195, 191, 195, 198, 199, 194, 198, 199 | 4.0 | 5.9 | 0.1548 | no | 94.8% to 98.8% | 86% |
| Qwen3-0.6B-Base | every weight | 50 | 177, 183, 169, 144, 175, 177, 179, 178, 177, 183 | 19.5 | 12.4 | under 0.0001 | yes | 73.3% to 94.6% | 56% |
| Qwen3-0.6B-Base | every weight | 100 | 172, 185, 187, 123, 183, 154, 184, 157, 179, 186 | 32.0 | 13.4 | under 0.0001 | yes | 60.0% to 91.3% | 31% |
| Qwen3-0.6B-Base | every weight | 200 | 139, 140, 171, 117, 157, 120, 179, 146, 141, 176 | 31.0 | 13.5 | under 0.0001 | yes | 60.0% to 91.4% | 21% |

The losses are averages over the ten runs, each measured on the same 128 windows. For the new
text those come from the last 10% of Tiny Shakespeare, which no run trained on.

| Model | Trained | Learning rate | Steps | Loss on new text | Loss on the old text |
| ----- | ------- | ------------: | ----: | ---------------: | -------------------: |
| SmolLM2-360M | LoRA | 0.001 | 0 | 3.71 | 0.43 |
| SmolLM2-360M | LoRA | 0.001 | 10 | 3.48 | 0.43 |
| SmolLM2-360M | LoRA | 0.001 | 20 | 3.33 | 0.45 |
| SmolLM2-360M | LoRA | 0.001 | 50 | 3.23 | 0.50 |
| SmolLM2-360M | LoRA | 0.001 | 100 | 3.21 | 0.56 |
| SmolLM2-360M | LoRA | 0.001 | 200 | 3.19 | 0.59 |
| SmolLM2-360M | every weight | 0.0001 | 0 | 3.71 | 0.43 |
| SmolLM2-360M | every weight | 0.0001 | 10 | 3.26 | 0.51 |
| SmolLM2-360M | every weight | 0.0001 | 20 | 3.24 | 0.54 |
| SmolLM2-360M | every weight | 0.0001 | 50 | 3.20 | 0.60 |
| SmolLM2-360M | every weight | 0.0001 | 100 | 3.19 | 0.64 |
| SmolLM2-360M | every weight | 0.0001 | 200 | 3.19 | 0.67 |
| Qwen3-0.6B-Base | LoRA | 0.001 | 0 | 9.70 | 0.34 |
| Qwen3-0.6B-Base | LoRA | 0.001 | 10 | 4.53 | 0.85 |
| Qwen3-0.6B-Base | LoRA | 0.001 | 20 | 4.22 | 1.09 |
| Qwen3-0.6B-Base | LoRA | 0.001 | 50 | 4.02 | 0.92 |
| Qwen3-0.6B-Base | LoRA | 0.001 | 100 | 3.95 | 0.99 |
| Qwen3-0.6B-Base | LoRA | 0.001 | 200 | 3.89 | 1.01 |
| Qwen3-0.6B-Base | every weight | 1e-05 | 0 | 9.70 | 0.34 |
| Qwen3-0.6B-Base | every weight | 1e-05 | 10 | 4.21 | 0.48 |
| Qwen3-0.6B-Base | every weight | 1e-05 | 20 | 4.03 | 0.79 |
| Qwen3-0.6B-Base | every weight | 1e-05 | 50 | 3.87 | 0.94 |
| Qwen3-0.6B-Base | every weight | 1e-05 | 100 | 3.79 | 0.96 |
| Qwen3-0.6B-Base | every weight | 1e-05 | 200 | 3.76 | 0.96 |

## What to keep in mind

- **The draws are shared.** At a given step every run is sampled with the same random numbers,
  as in forgetting.md, so chance moves the ten counts together. The simulation behind p draws
  ten runs independently, so p is only a rough guide here. The exact rates don't depend on
  any draw, and at all nine checkpoints they're further apart than the interval too.
- **An exact rate is for one way to say it.** It's the probability of " kiwi" in the tokens the
  model normally uses. A sample counts if it starts with " kiwi", so "kiwis" counts too.
- **What you see depends on the learning rate.** In the first three parts the pilot took the
  highest one, and at the lowest no pilot run lost the behavior within 200 steps. For Qwen3 with
  every weight the highest was too fast, with the behavior gone by step 10. It took the lowest,
  which put the two pilot seeds between 5% and 95% six times, and the middle one did so five times.
  Someone who fine-tunes gently may never reach that stretch, or may stop inside it.
- **Don't compare LoRA with every weight here.** They ran at different learning rates, each
  picked to show the change, so the tables don't say which one forgets less.
- **Qwen3's loss on Shakespeare was high after the teaching.** It's 9.70 before any fine-tuning,
  and ten steps later 4.53 with LoRA and 4.21 with every weight. I didn't measure it before the
  teaching, so I can't say how much of that the teaching did.

## Changes to the plan

The rule, the seeds, the learning rates to try, the checkpoints and the limit for p are as
planned. One thing went differently: two jobs reached their time limit.

- The first stopped after seven of the ten seeds of SmolLM2 with every weight. That part was run
  again from its start, pilot included, in a second job. Its first seven seeds came out the same as
  before, to the last digit. They're in [the results file](../experiments/seed_spread_results.json)
  as `cut_off`, and nothing on this page counts them twice.
- The second stopped during the pilot for Qwen3 with every weight, before any of it was saved. A
  third job ran that part. It taught the model again and got the same starting point, to the last
  digit. This page was first published without that part, and said so.

To repeat it, on a machine with a GPU:

```bash
pip install torch transformers peft
rm experiments/seed_spread_results.json      # or it finds everything done
python experiments/seed_spread.py run
python experiments/seed_spread.py            # prints the tables
```
