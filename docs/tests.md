# What the tests check

The tests are in `tests/test_forge.py`, apart from the comparison with PEFT.

| Claim | Test |
| ----- | ---- |
| The hand-written gradients for LoRA, DoRA and LoRA over an int8 base match finite differences, layer by layer | `test_lora_input_gradient`, `test_lora_adapter_gradients`, `test_dora_gradients`, `test_quantized_lora_gradients_unaffected`, `test_lora_head_gradients`, `test_dora_head_gradients`, `test_gqa_lora_head_gradients` |
| The LoRA and DoRA gradients also match through the whole model, as the optimizer receives them (checked on the adapters of the first layer's attention, one head of them if there are several) | `test_model_adapter_gradients_match_finite_differences` |
| LoRA gives the outputs and gradients that [PEFT](https://github.com/huggingface/peft), Hugging Face's library, gives with the same weights: in one layer, in an attention head, and in a Llama-style model, whose adapters are also the same after 20 training steps. DoRA does too with `detach_norm=True`, which leaves out a term as PEFT does on purpose ([why](concepts/lora-dora-qlora.md#the-term-peft-leaves-out)). The model has one head then | `tests/against_peft.py`, which CI runs |
| On the real GPT-2, LoRA had the same loss as PEFT at each of 100 steps, and docs/gpt2.md has the numbers of that run | `experiments/gpt2_lora.py`, which stops if they differ, and `test_gpt2_page_matches_the_results` |
| `detach_norm` is off unless you ask for it. It changes no output, and gives the gradient of DoRA's formula with the columns' lengths held constant, in every head | `test_dora_detach_norm_holds_the_lengths_constant`, `test_dora_head_detach_norm_holds_the_lengths_constant`, `test_apply_lora_passes_detach_norm_to_every_head` |
| A fresh adapter changes nothing: with LoRA every logit stays bit-identical, and with DoRA it stays the same up to float32 rounding | `test_lora_zero_init_is_noop`, `test_dora_zero_init_is_noop`, `test_fresh_adapters_leave_model_logits_unchanged` |
| Fine-tuning moves only the adapters; every base weight stays bit-identical and in place, so no adapter can use a changed copy of it | `test_finetune_leaves_base_frozen`, `test_dora_finetune_leaves_base_frozen`, `test_gqa_lora_finetune_leaves_base_frozen`, `test_base_unchanged_catches_a_write_and_a_swapped_copy` |
| Fine-tuning lowers the loss, and the perplexity on the text it was tuned on | `test_lora_finetune_reduces_loss`, `test_dora_finetune_reduces_loss`, `test_perplexity_lower_after_adapting` |
| A merged adapter gives the same outputs as the frozen layer plus the adapter | `test_lora_merged_weight_matches_forward`, `test_dora_merged_matches_forward`, `test_merged_adapter_head_matches_unmerged` |
| DoRA's magnitude vector is the length of each merged weight column, as long as it's positive and the column isn't close to zero | `test_dora_magnitude_times_direction_rebuilds_weight` |
| On compare_dora's task, fitting one linear map at the same rank and number of steps, DoRA ends at about half LoRA's mean squared error (0.33 vs 0.63, each pinned to within 0.01) | `test_dora_beats_lora_on_the_compare_task` |
| int8 storage is about 4x smaller, and every weight comes back within half a quantization step | `test_quantization_saves_memory`, `test_int8_error_within_half_a_step` |
| Adapters learn over an int8 base exactly as over a float copy of the dequantized weights, and can absorb part of the rounding error | `test_quantized_lora_gradients_unaffected`, `test_qlora_adapters_reduce_quantization_error` |
| The parameter count includes every base parameter, not just attention | `test_param_count_total_is_complete` |
| The demo trains 5,120 of its 104,064 parameters (4.9%) and prints that every base weight is unchanged, as the README quotes | `test_demo_prints_the_counts_and_frozen_check_the_readme_quotes` |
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


