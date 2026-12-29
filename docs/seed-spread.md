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

Not run yet.
