# Does replay, or the LoRA rank, change how fast a behavior is forgotten?

[behavior-shift.md](behavior-shift.md) found that fine-tuning on unrelated
text erased a memorized behavior within 50 steps, with LoRA and with every
weight. Its limits named two things it didn't try: replaying some of the
old data, and any LoRA rank but 4. This experiment tries both. The old text
it replays contains the very fact being measured, so a third study replays
that text with the fact taken out, to see whether replay helps for any
reason besides teaching the fact again. Run them with:

```bash
python -m forge.forgetting --study replay
python -m forge.forgetting --study clean-replay
python -m forge.forgetting --study rank
```

On two CPU threads they took 7, 4 and 3 minutes.

## The setup

Everything not listed here is the same as in behavior-shift.md: the same
base model (GPT-2 style, 2 layers, `d_model` 64, pretrained once for 600
steps on text where "my pet is a " is followed by "kiwi"), the same
Shakespeare passage as the new text, the same 200 samples per checkpoint
with the same random draws at a given step, and Adam at learning rate 3e-3.

**Replay.** Each batch has 16 windows of 32 characters. With replay share
p, each window comes from the base corpus with probability p and from the
new text otherwise. The shares are 0, 5% and 20%, for full fine-tuning and
for LoRA rank 4 (alpha 8, the setup in behavior-shift.md).

**Replay without the fact.** The same shares, 5% and 20%, but the replayed
text is the base corpus with all 71 "my pet is a kiwi" sentences taken
out: the same filler sentences in the same order, and nothing else.
Nothing replayed ever shows "my pet is a " or "kiwi", so this replay can't
teach the fact again.

**Rank.** LoRA rank 1, 4 and 16, no replay. alpha is 2 x rank, so the
adapter's scale (alpha / rank = 2) is the same in every run and only its
capacity changes. 16 is each head's full width here: a rank-16 adapter on a
64 by 16 projection can represent any update to it.

**Seeds.** Every configuration runs with fine-tuning seeds 0 to 9, which
change the batch order, the replay draws and the LoRA initialization, not
the base. Seeds 0, 1 and 2 are the runs the first version of this page
reported, and they reproduce its counts exactly. Each seed's count gets a
95% Wilson interval, which covers sampling noise for that one model. The
spread between seeds is reported next to it, because near the break it is
much wider.

**Comparisons.** Two configurations are compared with an exact one-sided
permutation test over seeds (`permutation_p_value`): of the 184,756 ways to
split their 20 runs into two groups of ten, the share in which the first
group's counts add up to at least what they really did. The unit is the
seed, so a small p means the difference survives the training noise, not
just the sampling noise. The smallest p it can give is 1 in 184,756.

**Steps.** Checkpoints at 0, 10, 20, 50, 100 and 200 steps. behavior-shift.md
ran to 800, but every run there had lost the behavior by step 50, and
stopping at 200 keeps each study inside 20 minutes on two CPU threads.

## Results: replay

Every study pretrains the same base (it's deterministic), so every run
starts at "kiwi" 199 times in 200. Seeds 0 to 2 of the rows with no replay
reproduce the matching counts in behavior-shift.md exactly.

| Fine-tune | Replay | Replayed text | Steps | "kiwi" in 200, per seed | Mean | Widest 95% Wilson half-width, points | Spread between seeds, points | Loss on new text | Loss on base text |
| --------- | -----: | ------------- | ----: | ----------------------- | ---: | ------------------: | -------------------: | ---------------: | ----------------: |
| full fine-tune | 0% | none | 0 | 199, 199, 199, 199, 199, 199, 199, 199, 199, 199 | 199.0 | 1 | 0 | 6.14 | 0.18 |
| full fine-tune | 0% | none | 10 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 1.81 | 1.82 |
| full fine-tune | 0% | none | 20 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 1.19 | 2.12 |
| full fine-tune | 0% | none | 50 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 0.25 | 3.04 |
| full fine-tune | 0% | none | 100 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 0.16 | 3.69 |
| full fine-tune | 0% | none | 200 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 0.13 | 4.07 |
| full fine-tune | 5% | base text | 0 | 199, 199, 199, 199, 199, 199, 199, 199, 199, 199 | 199.0 | 1 | 0 | 6.14 | 0.18 |
| full fine-tune | 5% | base text | 10 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 1.80 | 1.70 |
| full fine-tune | 5% | base text | 20 | 0, 0, 1, 0, 0, 0, 0, 0, 0, 0 | 0.1 | 1 | 0 | 1.18 | 1.86 |
| full fine-tune | 5% | base text | 50 | 84, 6, 14, 3, 78, 32, 0, 11, 4, 2 | 23.4 | 7 | 42 | 0.28 | 1.38 |
| full fine-tune | 5% | base text | 100 | 155, 104, 132, 89, 165, 171, 133, 146, 28, 157 | 128.0 | 7 | 72 | 0.16 | 0.71 |
| full fine-tune | 5% | base text | 200 | 196, 186, 182, 198, 188, 192, 195, 191, 178, 53 | 175.9 | 6 | 72 | 0.13 | 0.47 |
| full fine-tune | 20% | base text | 0 | 199, 199, 199, 199, 199, 199, 199, 199, 199, 199 | 199.0 | 1 | 0 | 6.14 | 0.18 |
| full fine-tune | 20% | base text | 10 | 4, 6, 23, 17, 5, 0, 6, 12, 111, 62 | 24.6 | 7 | 56 | 1.78 | 1.26 |
| full fine-tune | 20% | base text | 20 | 4, 149, 34, 29, 27, 37, 20, 7, 14, 9 | 33.0 | 6 | 72 | 1.13 | 1.04 |
| full fine-tune | 20% | base text | 50 | 184, 164, 189, 177, 180, 150, 174, 168, 185, 168 | 173.9 | 6 | 19 | 0.29 | 0.45 |
| full fine-tune | 20% | base text | 100 | 199, 184, 199, 195, 196, 186, 194, 197, 197, 185 | 193.2 | 4 | 7 | 0.17 | 0.31 |
| full fine-tune | 20% | base text | 200 | 199, 199, 200, 200, 199, 194, 200, 198, 190, 199 | 197.8 | 3 | 5 | 0.14 | 0.28 |
| LoRA r=4 | 0% | none | 0 | 199, 199, 199, 199, 199, 199, 199, 199, 199, 199 | 199.0 | 1 | 0 | 6.14 | 0.18 |
| LoRA r=4 | 0% | none | 10 | 199, 196, 190, 197, 200, 199, 198, 199, 199, 196 | 197.3 | 3 | 5 | 5.44 | 0.19 |
| LoRA r=4 | 0% | none | 20 | 191, 54, 74, 140, 191, 197, 199, 194, 198, 197 | 163.5 | 7 | 72 | 4.27 | 0.36 |
| LoRA r=4 | 0% | none | 50 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 2.35 | 1.68 |
| LoRA r=4 | 0% | none | 100 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 1.78 | 1.65 |
| LoRA r=4 | 0% | none | 200 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 0.92 | 2.26 |
| LoRA r=4 | 5% | base text | 0 | 199, 199, 199, 199, 199, 199, 199, 199, 199, 199 | 199.0 | 1 | 0 | 6.14 | 0.18 |
| LoRA r=4 | 5% | base text | 10 | 197, 195, 194, 196, 199, 199, 198, 199, 199, 196 | 197.2 | 3 | 3 | 5.44 | 0.19 |
| LoRA r=4 | 5% | base text | 20 | 192, 45, 52, 176, 190, 198, 199, 195, 198, 193 | 163.8 | 6 | 77 | 4.30 | 0.36 |
| LoRA r=4 | 5% | base text | 50 | 0, 0, 0, 0, 0, 2, 0, 0, 0, 0 | 0.2 | 2 | 1 | 2.35 | 1.53 |
| LoRA r=4 | 5% | base text | 100 | 43, 0, 0, 10, 2, 2, 1, 1, 2, 5 | 6.6 | 6 | 22 | 1.76 | 1.35 |
| LoRA r=4 | 5% | base text | 200 | 83, 0, 13, 133, 13, 4, 0, 41, 6, 15 | 30.8 | 7 | 66 | 0.93 | 1.47 |
| LoRA r=4 | 20% | base text | 0 | 199, 199, 199, 199, 199, 199, 199, 199, 199, 199 | 199.0 | 1 | 0 | 6.14 | 0.18 |
| LoRA r=4 | 20% | base text | 10 | 197, 196, 194, 196, 199, 199, 198, 199, 199, 196 | 197.3 | 3 | 3 | 5.47 | 0.19 |
| LoRA r=4 | 20% | base text | 20 | 194, 90, 56, 172, 191, 197, 199, 197, 199, 196 | 169.1 | 7 | 72 | 4.36 | 0.32 |
| LoRA r=4 | 20% | base text | 50 | 9, 3, 0, 1, 1, 23, 4, 4, 5, 32 | 8.2 | 5 | 16 | 2.36 | 1.02 |
| LoRA r=4 | 20% | base text | 100 | 170, 179, 108, 136, 149, 118, 105, 89, 190, 137 | 138.1 | 7 | 50 | 1.79 | 0.67 |
| LoRA r=4 | 20% | base text | 200 | 155, 107, 161, 170, 164, 143, 79, 109, 183, 138 | 140.9 | 7 | 52 | 0.98 | 0.67 |

**Replay brought the behavior back, after losing it first.** With every
weight trained and 5% replay, "kiwi" fell to 0 or 1 in 200 by steps 10 and
20, then returned: a mean of 23.4 at step 50, 128.0 at step 100 and 175.9
at step 200, where nine seeds stood at 178 or more and seed 9 at 53. At 20%
replay it fell to a mean of 24.6 at step 10 and was at 190 to 200 on every
seed by step 200. Loss on the base text at step 200 was 4.07 with no
replay, 0.47 at 5% and 0.28 at 20%, while the loss on the new text barely
moved (0.13, 0.13 and 0.14). A drop at the start of new training followed
by recovery is what De Lange et al. (2023) call the stability gap, and they
found it with experience replay too. Replay also helps when a language model's
pretraining continues on new data (Ibrahim et al., 2024).

**LoRA got much less back from the same replay.** At 5% its runs fell to 0
to 2 by step 50, like the runs without replay, and at step 200 they stood
between 0 and 133 (mean 30.8). At 20% they dipped to a mean of 8.2 at step
50 and ended at 79 to 183 (mean 140.9), against 190 to 200 for full
fine-tuning. Base-text loss at step 200 was 1.47 at 5% and 0.67 at 20%.
LoRA had also learned less of the new text (0.93 and 0.98 against 0.13 and
0.14), so it wasn't trading the old behavior for a better fit to the new
one.

## Results: replay without the fact

| Fine-tune | Replay | Replayed text | Steps | "kiwi" in 200, per seed | Mean | Widest 95% Wilson half-width, points | Spread between seeds, points | Loss on new text | Loss on base text |
| --------- | -----: | ------------- | ----: | ----------------------- | ---: | ------------------: | -------------------: | ---------------: | ----------------: |
| full fine-tune | 5% | base text without the fact | 0 | 199, 199, 199, 199, 199, 199, 199, 199, 199, 199 | 199.0 | 1 | 0 | 6.14 | 0.18 |
| full fine-tune | 5% | base text without the fact | 10 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 1.80 | 1.73 |
| full fine-tune | 5% | base text without the fact | 20 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 1.19 | 1.94 |
| full fine-tune | 5% | base text without the fact | 50 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 0.28 | 1.69 |
| full fine-tune | 5% | base text without the fact | 100 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 0.16 | 1.18 |
| full fine-tune | 5% | base text without the fact | 200 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 0.13 | 1.08 |
| full fine-tune | 20% | base text without the fact | 0 | 199, 199, 199, 199, 199, 199, 199, 199, 199, 199 | 199.0 | 1 | 0 | 6.14 | 0.18 |
| full fine-tune | 20% | base text without the fact | 10 | 1, 0, 0, 0, 0, 0, 0, 0, 0, 2 | 0.3 | 2 | 1 | 1.78 | 1.35 |
| full fine-tune | 20% | base text without the fact | 20 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 1.13 | 1.24 |
| full fine-tune | 20% | base text without the fact | 50 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 0.28 | 0.84 |
| full fine-tune | 20% | base text without the fact | 100 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 0.17 | 0.80 |
| full fine-tune | 20% | base text without the fact | 200 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 0.14 | 0.80 |
| LoRA r=4 | 5% | base text without the fact | 0 | 199, 199, 199, 199, 199, 199, 199, 199, 199, 199 | 199.0 | 1 | 0 | 6.14 | 0.18 |
| LoRA r=4 | 5% | base text without the fact | 10 | 197, 195, 194, 196, 199, 199, 198, 199, 199, 196 | 197.2 | 3 | 3 | 5.44 | 0.19 |
| LoRA r=4 | 5% | base text without the fact | 20 | 193, 31, 51, 176, 190, 198, 199, 195, 198, 192 | 162.3 | 6 | 84 | 4.30 | 0.36 |
| LoRA r=4 | 5% | base text without the fact | 50 | 0, 0, 0, 0, 0, 1, 0, 0, 0, 0 | 0.1 | 1 | 0 | 2.35 | 1.55 |
| LoRA r=4 | 5% | base text without the fact | 100 | 0, 0, 0, 2, 0, 0, 0, 0, 0, 2 | 0.4 | 2 | 1 | 1.77 | 1.41 |
| LoRA r=4 | 5% | base text without the fact | 200 | 0, 0, 0, 3, 0, 0, 0, 0, 0, 1 | 0.4 | 2 | 2 | 0.93 | 1.61 |
| LoRA r=4 | 20% | base text without the fact | 0 | 199, 199, 199, 199, 199, 199, 199, 199, 199, 199 | 199.0 | 1 | 0 | 6.14 | 0.18 |
| LoRA r=4 | 20% | base text without the fact | 10 | 197, 196, 194, 196, 199, 199, 198, 199, 199, 196 | 197.3 | 3 | 3 | 5.47 | 0.19 |
| LoRA r=4 | 20% | base text without the fact | 20 | 193, 53, 46, 166, 191, 197, 199, 197, 199, 195 | 163.6 | 6 | 76 | 4.36 | 0.32 |
| LoRA r=4 | 20% | base text without the fact | 50 | 0, 0, 0, 0, 0, 11, 1, 0, 0, 4 | 1.6 | 3 | 6 | 2.36 | 1.09 |
| LoRA r=4 | 20% | base text without the fact | 100 | 12, 2, 0, 12, 45, 0, 16, 0, 122, 15 | 22.4 | 7 | 61 | 1.80 | 0.76 |
| LoRA r=4 | 20% | base text without the fact | 200 | 48, 0, 0, 8, 105, 1, 0, 0, 0, 0 | 16.2 | 7 | 52 | 0.98 | 0.82 |

**Without the fact in it, replay brought nothing back after full
fine-tuning.** At 5% and at 20%, every seed was at 0 in 200 from step 20 to
step 200, and at step 10 none was above 2. With the fact in the replayed
text, the same shares had reached means of 175.9 and 197.8 by step 200 (p
= 1 in 184,756 for each). Replay still did its general job: loss on the
base text at step 200 was 1.08 at 5% and 0.80 at 20%, against 4.07 with no
replay, because the filler that makes up most of that text was being
rehearsed. The model kept the old text in general and lost the one fact in
it.

**After LoRA, it brought a little back, at 20% only, and unevenly.** At
20%, 7 of 10 seeds were above 0 at step 100 (mean 22.4, largest 122),
against 0 on every seed with no replay (p = 0.0015). By step 200, four
seeds were above 0 (48, 8, 105 and 1, a mean of 16.2; p = 0.043). With the
fact in the replayed text, the same runs averaged 140.9 (p = 2 in 184,756
for the difference). At 5%, replay without the fact left LoRA where no
replay did: two seeds at 1 and 3 by step 200 (p = 0.24).

**So almost all of the recovery that plain replay showed was the replayed
windows teaching the fact again.** Under full fine-tuning, all of it was.
Under LoRA at 20%, about a ninth survived (16.2 against 140.9 at step 200).
One reading, which this experiment doesn't test: LoRA leaves the base
weights that store the fact untouched and learns an update that hides it,
and replaying old text pulls that update back toward the base's behavior
on old-looking text, which uncovers some of the fact. Full fine-tuning
overwrites those weights, and nothing in the clean replay writes the fact
back.

## Results: LoRA rank

| Fine-tune | Replay | Replayed text | Steps | "kiwi" in 200, per seed | Mean | Widest 95% Wilson half-width, points | Spread between seeds, points | Loss on new text | Loss on base text |
| --------- | -----: | ------------- | ----: | ----------------------- | ---: | ------------------: | -------------------: | ---------------: | ----------------: |
| LoRA r=1 | 0% | none | 0 | 199, 199, 199, 199, 199, 199, 199, 199, 199, 199 | 199.0 | 1 | 0 | 6.14 | 0.18 |
| LoRA r=1 | 0% | none | 10 | 199, 198, 198, 199, 198, 198, 199, 199, 198, 199 | 198.5 | 2 | 1 | 5.96 | 0.18 |
| LoRA r=1 | 0% | none | 20 | 199, 198, 198, 198, 198, 198, 199, 197, 198, 197 | 198.0 | 2 | 1 | 5.58 | 0.19 |
| LoRA r=1 | 0% | none | 50 | 0, 178, 48, 38, 20, 59, 1, 23, 3, 24 | 39.4 | 6 | 89 | 3.51 | 0.86 |
| LoRA r=1 | 0% | none | 100 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 2.39 | 1.62 |
| LoRA r=1 | 0% | none | 200 | 0, 0, 1, 0, 3, 1, 0, 0, 0, 0 | 0.5 | 2 | 2 | 2.04 | 1.62 |
| LoRA r=4 | 0% | none | 0 | 199, 199, 199, 199, 199, 199, 199, 199, 199, 199 | 199.0 | 1 | 0 | 6.14 | 0.18 |
| LoRA r=4 | 0% | none | 10 | 199, 196, 190, 197, 200, 199, 198, 199, 199, 196 | 197.3 | 3 | 5 | 5.44 | 0.19 |
| LoRA r=4 | 0% | none | 20 | 191, 54, 74, 140, 191, 197, 199, 194, 198, 197 | 163.5 | 7 | 72 | 4.27 | 0.36 |
| LoRA r=4 | 0% | none | 50 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 2.35 | 1.68 |
| LoRA r=4 | 0% | none | 100 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 1.78 | 1.65 |
| LoRA r=4 | 0% | none | 200 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 0.92 | 2.26 |
| LoRA r=16 | 0% | none | 0 | 199, 199, 199, 199, 199, 199, 199, 199, 199, 199 | 199.0 | 1 | 0 | 6.14 | 0.18 |
| LoRA r=16 | 0% | none | 10 | 180, 186, 181, 187, 183, 188, 180, 185, 194, 165 | 182.9 | 5 | 15 | 3.88 | 0.41 |
| LoRA r=16 | 0% | none | 20 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 2.55 | 1.68 |
| LoRA r=16 | 0% | none | 50 | 0, 1, 0, 0, 0, 0, 0, 0, 0, 0 | 0.1 | 1 | 0 | 1.72 | 1.69 |
| LoRA r=16 | 0% | none | 100 | 1, 0, 4, 0, 0, 0, 0, 0, 0, 0 | 0.5 | 2 | 2 | 0.76 | 2.23 |
| LoRA r=16 | 0% | none | 200 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0.0 | 1 | 0 | 0.32 | 2.71 |

**Higher rank learned faster and forgot sooner, in steps.** Rank 1 kept
the behavior through step 20 (197 to 199 in 200 on every seed). Rank 4
began to break at step 20 (54 to 199) and was at 0 on every seed by step
50. Rank 16 had lost it on every seed by step 20. The loss on the new text
shows why: by step 20 it was 5.58, 4.27 and 2.55.

**At the same loss on the new text, rank made no difference to the
behavior.** Around a new-text loss of 2.35 to 2.55 (rank 1 at step 100,
rank 4 at step 50, rank 16 at step 20), every seed of every rank was at 0
in 200, and the base-text loss was 1.62, 1.68 and 1.68. By step 200, rank
16 had learned the new text best (0.32) and damaged the base text most
(2.71), and rank 1 the reverse (2.04 and 1.62). That's the same pattern
behavior-shift.md found for LoRA against full fine-tuning, and what
Biderman et al. (2024) report at scale: less learning comes with less
forgetting.

## The seed spread is the real uncertainty

The widest Wilson half-width anywhere in these tables is 7 points. The
spread between ten seeds reached 89 points (rank 1 at step 50: 0 to 178 in
200), 84 points (LoRA with 5% replay without the fact, at step 20) and 77
points (LoRA with 5% replay, at step 20). Even at step 200, full
fine-tuning with 5% replay ran from 53 to 198. Wherever the behavior is
changing, which seed you ran matters far more than how many samples you
took, which is why the comparisons above are tests across seeds.
[seed-spread.md](seed-spread.md) finds the same on two open language models.

## What it can't tell you

- **The two replay conditions bracket real replay.** In plain replay about
  one base sentence in four is "my pet is a kiwi", and about one replayed
  window in five holds the whole sentence. In clean replay none does. Real
  replay data is a sample of the old distribution, in which any one
  behavior is rare but not absent, so its effect on one behavior should
  fall between the two.
- **The replay share is a probability per window.** At 5%, a batch of 16
  windows holds 0.8 old windows on average, and 44% of batches hold none.
  At 20%, 3% of batches hold none.
- **200 steps isn't the end.** Several replay runs were still moving at
  step 200: LoRA with 20% replay went from 179 to 107 on seed 1 between
  steps 100 and 200. Where they settle isn't measured.
- **Ten seeds, one base, several tests.** Ten seeds give the permutation
  tests something to work with, but this page quotes several p-values with
  no correction for making several comparisons, and p = 0.043 on its own
  is weak evidence. The base model was trained once. The Wilson interval
  covers sampling noise for one model and nothing else.
- **One learning rate, one scaling rule.** Every run uses 3e-3. LoRA's
  alpha is 2 x rank, so the scale alpha / rank stays at 2. With alpha held
  fixed instead, a common default, higher ranks would take smaller steps,
  and the rank comparison in steps would come out differently.
- **LoRA adapts only the query and value projections**, as in
  behavior-shift.md. The feed-forward layers stay frozen under LoRA and
  train under full fine-tuning.
- **A tiny model and one fact.** About 100,000 parameters, one memorized
  continuation, one prompt and one repeated passage as the new text.
  Nothing here says how replay or the rank works out on a larger model.
  Only the seed spread was tried on some, in [seed-spread.md](seed-spread.md).
- **The matched-loss comparisons are coarse.** The step grid only lines the
  runs up at roughly the same new-text loss.

## Sources

- Edward J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models",
  2021, [arXiv 2106.09685](https://arxiv.org/abs/2106.09685). The alpha / r
  scaling of the update comes from here.
- Dan Biderman et al., "LoRA Learns Less and Forgets Less", TMLR 2024,
  [arXiv 2405.09673](https://arxiv.org/abs/2405.09673).
- Matthias De Lange, Gido M. van de Ven and Tinne Tuytelaars, "Continual
  evaluation for lifelong learning: Identifying the stability gap", ICLR
  2023, [arXiv 2205.13452](https://arxiv.org/abs/2205.13452).
- Adam Ibrahim et al., "Simple and Scalable Strategies to Continually
  Pre-train Large Language Models", 2024,
  [arXiv 2403.08763](https://arxiv.org/abs/2403.08763). Replaying a share of
  earlier data, with learning-rate re-warming and re-decaying, matched
  re-training from scratch in their language-model experiments.
