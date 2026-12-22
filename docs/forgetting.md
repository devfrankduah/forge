# Does replay, or the LoRA rank, change how fast a behavior is forgotten?

[behavior-shift.md](behavior-shift.md) found that fine-tuning on unrelated
text erased a memorized behavior within 50 steps, with LoRA and with every
weight. Its limits named two things it didn't try: replaying some of the
old data, and any LoRA rank but 4. This experiment tries both. Run it with:

```bash
python -m forge.forgetting --study replay
python -m forge.forgetting --study rank
```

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

**Rank.** LoRA rank 1, 4 and 16, no replay. alpha is 2 x rank, so the
adapter's scale (alpha / rank = 2) is the same in every run and only its
capacity changes. 16 is each head's full width here: a rank-16 adapter on a
64 by 16 projection can represent any update to it.

**Seeds.** Every configuration runs with fine-tuning seeds 0, 1 and 2, which
change the batch order, the replay draws and the LoRA initialization, not
the base. Each seed's count gets a 95% Wilson interval, which covers
sampling noise for that one model. The spread between seeds is reported
next to it, because near the break it is much wider.

**Steps.** Checkpoints at 0, 10, 20, 50, 100 and 200 steps. behavior-shift.md
ran to 800, but every run there had lost the behavior by step 50, and
stopping at 200 keeps each study inside 20 minutes on two CPU threads.

## Results: replay

Both studies pretrain the same base (it's deterministic), so every run
starts at "kiwi" 199 times in 200. The rows with no replay reproduce the
matching seed counts in behavior-shift.md exactly.

| Fine-tune | Replay | Steps | "kiwi" in 200, per seed | Widest 95% Wilson half-width, points | Spread between seeds, points | Loss on new text | Loss on base text |
| --------- | -----: | ----: | ----------------------- | ------------------: | -------------------: | ---------------: | ----------------: |
| full fine-tune | 0% | 0 | 199, 199, 199 | 1 | 0 | 6.14 | 0.18 |
| full fine-tune | 0% | 10 | 0, 0, 0 | 1 | 0 | 1.76 | 1.77 |
| full fine-tune | 0% | 20 | 0, 0, 0 | 1 | 0 | 1.13 | 2.11 |
| full fine-tune | 0% | 50 | 0, 0, 0 | 1 | 0 | 0.24 | 3.13 |
| full fine-tune | 0% | 100 | 0, 0, 0 | 1 | 0 | 0.15 | 3.79 |
| full fine-tune | 0% | 200 | 0, 0, 0 | 1 | 0 | 0.12 | 4.15 |
| full fine-tune | 5% | 0 | 199, 199, 199 | 1 | 0 | 6.14 | 0.18 |
| full fine-tune | 5% | 10 | 0, 0, 0 | 1 | 0 | 1.79 | 1.71 |
| full fine-tune | 5% | 20 | 0, 0, 1 | 1 | 0 | 1.18 | 1.86 |
| full fine-tune | 5% | 50 | 84, 6, 14 | 7 | 39 | 0.28 | 1.35 |
| full fine-tune | 5% | 100 | 155, 104, 132 | 7 | 26 | 0.16 | 0.68 |
| full fine-tune | 5% | 200 | 196, 186, 182 | 4 | 7 | 0.12 | 0.51 |
| full fine-tune | 20% | 0 | 199, 199, 199 | 1 | 0 | 6.14 | 0.18 |
| full fine-tune | 20% | 10 | 4, 6, 23 | 4 | 10 | 1.77 | 1.25 |
| full fine-tune | 20% | 20 | 4, 149, 34 | 6 | 72 | 1.12 | 0.97 |
| full fine-tune | 20% | 50 | 184, 164, 189 | 5 | 12 | 0.29 | 0.44 |
| full fine-tune | 20% | 100 | 199, 184, 199 | 4 | 7 | 0.17 | 0.30 |
| full fine-tune | 20% | 200 | 199, 199, 200 | 1 | 1 | 0.14 | 0.27 |
| LoRA r=4 | 0% | 0 | 199, 199, 199 | 1 | 0 | 6.14 | 0.18 |
| LoRA r=4 | 0% | 10 | 199, 196, 190 | 3 | 5 | 5.44 | 0.19 |
| LoRA r=4 | 0% | 20 | 191, 54, 74 | 7 | 68 | 4.24 | 0.35 |
| LoRA r=4 | 0% | 50 | 0, 0, 0 | 1 | 0 | 2.33 | 1.76 |
| LoRA r=4 | 0% | 100 | 0, 0, 0 | 1 | 0 | 1.77 | 1.71 |
| LoRA r=4 | 0% | 200 | 0, 0, 0 | 1 | 0 | 0.91 | 2.30 |
| LoRA r=4 | 5% | 0 | 199, 199, 199 | 1 | 0 | 6.14 | 0.18 |
| LoRA r=4 | 5% | 10 | 197, 195, 194 | 3 | 2 | 5.43 | 0.19 |
| LoRA r=4 | 5% | 20 | 192, 45, 52 | 6 | 74 | 4.27 | 0.36 |
| LoRA r=4 | 5% | 50 | 0, 0, 0 | 1 | 0 | 2.35 | 1.59 |
| LoRA r=4 | 5% | 100 | 43, 0, 0 | 6 | 22 | 1.76 | 1.36 |
| LoRA r=4 | 5% | 200 | 83, 0, 13 | 7 | 42 | 0.92 | 1.58 |
| LoRA r=4 | 20% | 0 | 199, 199, 199 | 1 | 0 | 6.14 | 0.18 |
| LoRA r=4 | 20% | 10 | 197, 196, 194 | 3 | 2 | 5.46 | 0.19 |
| LoRA r=4 | 20% | 20 | 194, 90, 56 | 7 | 69 | 4.35 | 0.33 |
| LoRA r=4 | 20% | 50 | 9, 3, 0 | 3 | 4 | 2.36 | 1.05 |
| LoRA r=4 | 20% | 100 | 170, 179, 108 | 7 | 36 | 1.78 | 0.65 |
| LoRA r=4 | 20% | 200 | 155, 107, 161 | 7 | 27 | 0.97 | 0.68 |

**Replay brought the behavior back, after losing it first.** With every
weight trained and 5% replay, "kiwi" fell to 0 or 1 in 200 by steps 10 and
20, then returned: 6 to 84 at step 50, 104 to 155 at 100, and 182 to 196 at
200. At 20% replay it fell to 4 to 23 at step 10 and was back to 199 or 200
on every seed by step 200. Loss on the base text at step 200 was 4.15 with
no replay, 0.51 at 5% and 0.27 at 20%, while the loss on the new text
barely moved (0.12, 0.12 and 0.14). A drop at the start of new training
followed by recovery is what De Lange et al. (2023) call the stability gap,
and they found it with experience replay too. Replay is also the standard
defense when continuing to pretrain a language model on new data (Ibrahim
et al., 2024).

**LoRA got much less back from the same replay.** At 5% its runs fell to 0
by step 50 like the run without replay, and at step 200 they stood at 0, 13
and 83 in 200. At 20% they dipped to 0 to 9 at step 50 and ended at 107 to
161, against 199 to 200 for full fine-tuning. Base-text loss at step 200 was
1.58 at 5% and 0.68 at 20%. LoRA had also learned less of the new text
(0.92 to 0.97 against about 0.13), so it wasn't trading the old behavior
for a better fit to the new one. This experiment doesn't show why. One
untested guess: full fine-tuning can rebuild the fact anywhere in the
network from the replayed windows, while LoRA can only change the query
and value projections.

## Results: LoRA rank

| Fine-tune | Replay | Steps | "kiwi" in 200, per seed | Widest 95% Wilson half-width, points | Spread between seeds, points | Loss on new text | Loss on base text |
| --------- | -----: | ----: | ----------------------- | ------------------: | -------------------: | ---------------: | ----------------: |
| LoRA r=1 | 0% | 0 | 199, 199, 199 | 1 | 0 | 6.14 | 0.18 |
| LoRA r=1 | 0% | 10 | 199, 198, 198 | 2 | 1 | 5.96 | 0.18 |
| LoRA r=1 | 0% | 20 | 199, 198, 198 | 2 | 1 | 5.59 | 0.19 |
| LoRA r=1 | 0% | 50 | 0, 178, 48 | 6 | 89 | 3.65 | 0.79 |
| LoRA r=1 | 0% | 100 | 0, 0, 0 | 1 | 0 | 2.42 | 1.59 |
| LoRA r=1 | 0% | 200 | 0, 0, 1 | 1 | 0 | 2.04 | 1.64 |
| LoRA r=4 | 0% | 0 | 199, 199, 199 | 1 | 0 | 6.14 | 0.18 |
| LoRA r=4 | 0% | 10 | 199, 196, 190 | 3 | 5 | 5.44 | 0.19 |
| LoRA r=4 | 0% | 20 | 191, 54, 74 | 7 | 68 | 4.24 | 0.35 |
| LoRA r=4 | 0% | 50 | 0, 0, 0 | 1 | 0 | 2.33 | 1.76 |
| LoRA r=4 | 0% | 100 | 0, 0, 0 | 1 | 0 | 1.77 | 1.71 |
| LoRA r=4 | 0% | 200 | 0, 0, 0 | 1 | 0 | 0.91 | 2.30 |
| LoRA r=16 | 0% | 0 | 199, 199, 199 | 1 | 0 | 6.14 | 0.18 |
| LoRA r=16 | 0% | 10 | 180, 186, 181 | 4 | 3 | 3.85 | 0.39 |
| LoRA r=16 | 0% | 20 | 0, 0, 0 | 1 | 0 | 2.54 | 1.63 |
| LoRA r=16 | 0% | 50 | 0, 1, 0 | 1 | 0 | 1.71 | 1.65 |
| LoRA r=16 | 0% | 100 | 1, 0, 4 | 2 | 2 | 0.75 | 2.18 |
| LoRA r=16 | 0% | 200 | 0, 0, 0 | 1 | 0 | 0.32 | 2.72 |

**Higher rank learned faster and forgot sooner, in steps.** Rank 1 kept
the behavior through step 20 (198 or 199 in 200), rank 4 broke at step 20,
and rank 16 had lost it on every seed by step 20. The loss on the new text
shows why: by step 20 it was 5.59, 4.24 and 2.54.

**At the same loss on the new text, rank made no difference to the
behavior.** Around a new-text loss of 2.3 to 2.5 (rank 1 at step 100, rank
4 at step 50, rank 16 at step 20), every seed of every rank was at 0 in
200, and the base-text loss was 1.59, 1.76 and 1.63. By step 200, rank 16
had learned the new text best (0.32) and damaged the base text most (2.72),
and rank 1 the reverse (2.04 and 1.64). That's the same pattern
behavior-shift.md found for LoRA against full fine-tuning, and what
Biderman et al. (2024) report at scale: less learning comes with less
forgetting.

## The seed spread is the real uncertainty

The widest Wilson half-width anywhere in these tables is 7 points. The
spread between three seeds reached 89 points (rank 1 at step 50: 0, 178
and 48 in 200), 74 points (LoRA with 5% replay at step 20) and 72 points
(full fine-tuning with 20% replay at step 20). Wherever the behavior is
changing, which seed you ran matters far more than how many samples you
took.

## What it can't tell you

- **The replayed text contains the answer.** About one base sentence in
  four is "my pet is a kiwi", and about one replayed window in five holds
  the whole sentence. Replay here is close to rehearsing the exact behavior
  being measured. Real replay data is a sample of the old distribution, in
  which any one behavior is rare, so treat this recovery as an upper bound
  for a single behavior.
- **The replay share is a probability per window.** At 5%, a batch of 16
  windows holds 0.8 old windows on average, and 44% of batches hold none.
  At 20%, 3% of batches hold none.
- **200 steps isn't the end.** Several replay runs were still moving at
  step 200: LoRA with 20% replay went from 179 to 107 on seed 1 between
  steps 100 and 200. Where they settle isn't measured.
- **Three seeds, one base.** The spread between seeds is the honest error
  bar here, and three seeds give a rough one. The base model was trained
  once. The Wilson interval covers sampling noise for one model and
  nothing else.
- **One learning rate, one scaling rule.** Every run uses 3e-3. LoRA's
  alpha is 2 x rank, so the scale alpha / rank stays at 2. With alpha held
  fixed instead, a common default, higher ranks would take smaller steps,
  and the rank comparison in steps would come out differently.
- **LoRA adapts only the query and value projections**, as in
  behavior-shift.md. The feed-forward layers stay frozen under LoRA and
  train under full fine-tuning.
- **A tiny model and one fact.** About 100,000 parameters, one memorized
  continuation, one prompt and one repeated passage as the new text.
  Nothing here says how this scales.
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
