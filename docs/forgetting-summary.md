# What fine-tuning forgets, in two pages

Fine-tune a model on new text and it can lose things it knew. I took a tiny
transformer that had learned one fact, trained it on unrelated text, and counted
how often it still gave the fact.

It lost the fact within 50 steps, whether I trained every weight or only a rank-4 LoRA
adapter. Drawing 5% of the training windows from the old text brought the fact back.
But almost all of that was the old text teaching the fact again: with the fact taken
out of the replayed text, full fine-tuning never recovered it.

## The setup

The model has two layers and about 105,000 parameters, and reads one character at a
time. It was trained until it finished "my pet is a " with "kiwi" 199 times in 200.
Then I made copies and trained each on a Shakespeare passage that never says "pet"
or "kiwi", either on every weight or on a LoRA adapter only.

In some runs part of each batch came from the old text. That's called replay, and
it's the usual defense against forgetting. I ran it two ways: with the old text as it
was, and with all 71 kiwi sentences removed from it. Every setting ran with ten
random seeds, and at each checkpoint the model finished the prompt 200 times.

## What happened

The mean number of "kiwi" answers in 200, after 200 steps:

| Trained | No replay | 5% replay | 20% replay | 5%, fact removed | 20%, fact removed |
| ------- | --------: | --------: | ---------: | ---------------: | ----------------: |
| every weight | 0.0 | 175.9 | 197.8 | 0.0 | 0.0 |
| LoRA, rank 4 | 0.0 | 30.8 | 140.9 | 0.4 | 16.2 |

**The model forgot first and recovered later.** With 5% replay, full fine-tuning
dropped to almost no "kiwi" by step 10 and climbed back over the next 190. A test at
the end of training would have missed the dip.

**Replay taught the fact again. It didn't protect it.** The two right-hand columns
are the test of that. The filler sentences were still being replayed there, and the
model kept those: with 20% replay its loss on the old text ended at 0.80, against
4.07 with none. It kept the old text in general and lost the one fact nobody
repeated.

**LoRA got less from the same replay.** It reached 30.8 at 5%, where full
fine-tuning reached 175.9. It had learned less of the new text too, so it wasn't
trading one for the other. With the fact removed and 20% replay, a few LoRA runs did
get some of it back. One explanation is that LoRA leaves the original weights alone
and only covers the fact up. I didn't test that.

**LoRA doesn't forget less for what it learns.** It holds on for more steps because it
learns more slowly. Compared at about the same loss on the new text, on three seeds,
full fine-tuning still gave the fact 5 to 41 times in 200 and LoRA never did. Ranks 1,
4 and 16 came out alike: at about the same loss, none of them still knew it.

## How sure this is

The difference between replay with and without the fact is as clear as ten seeds can
make it: for full fine-tuning, an exact permutation test gives p = 1 in 184,756 at
both 5% and 20%.

LoRA's small recovery without the fact is not that clear. At step 200 four of the ten
seeds had any, and p is 0.043, on a page with several tests and no correction for
that.

The seeds are the reason for running ten. Where the fact is being lost, two runs that
differ only in their seed can be 89 percentage points apart, while the sampling error
of one run is at most 7. One seed could have given a confident wrong answer.

## What it doesn't show

- It's one tiny model, one fact and one passage of new text. Nothing here says what
  a large model does.
- Real replay data would hold the fact sometimes. My two conditions are the extremes:
  about one replayed window in five has the whole sentence, or none do.
- Several runs were still changing at step 200, when I stopped.
- LoRA was applied to attention's query and value projections only, at one learning
  rate.

## If you fine-tune something

A low loss on the old data doesn't mean a particular behavior survived. Replay
without the fact ended with a fifth of the loss that no replay did, and the fact was
still at zero. If one behavior matters, test for it directly, during training as well
as at the end, and put examples of it in the replayed data.

The full tables, the tests and the sources are in [forgetting.md](forgetting.md), and
the first experiment is in [behavior-shift.md](behavior-shift.md). To run it:

```bash
python -m forge.forgetting --study replay
python -m forge.forgetting --study clean-replay
python -m forge.forgetting --study rank
```
