# Model: prompt, letter readout and the ms-swift changes

## How the model decides

Each question is one prompt (ms-swift's bare decision layout). **Every option is written behind a letter**, for all three question types.

```
[kind] score
[state] On Oct 24, 2023, Sensor A-99 in the Cooling Unit logged a pressure of 450 psi (limit: 400 psi). ...
[question] Rate the urgency of the situation based on the pressure reading and pending action.
[options]
A) 0: Reading is normal; no immediate action required.
B) 1: Reading is slightly high; monitor over 24 hours.
C) 2: Reading exceeds limit; requires immediate review.
D) 3: Critical failure imminent; immediate shutdown needed.
E) 4: Catastrophic event already occurred.
[decision]:
```

The model makes one forward pass. At the last token, the head takes the log-probabilities of the letter tokens `A`, `B`, …, one per option. Each kind has its own trainable bias block, and the result is divided by the fitted temperature:

$$p = \mathrm{softmax}_{\text{options}}\big((\log P(\text{letter}) + b_{\text{kind}}) / T_{\text{kind}}\big)$$

| Kind | Options | Order |
|---|---|---|
| `choice` | 2–26 | as given (shuffled once per question in the training data) |
| `noul` (yes/no) | 2 | false first, then true (`A) no …`, `B) yes …`) |
| `score` | 2–26 levels | lowest first (`A) 0: …`, `B) 1: …`) |

## Prompt templates

| `--template` | Prompt | Use |
|---|---|---|
| `generic_decision` (default) | the bare layout above, with no chat template | base (non-chat) models |
| `generic_decision_chat` | SemIf's chat prompt: a fixed system message ("Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. Respond with only its uppercase letter…"), then `{"evidence", "criterion", "options": [{"letter", "description"}]}` as the user turn, rendered with the model's chat template with thinking off (Qwen: `<think>\n\n</think>`; Gemma 4: an empty thought channel). The head reads the letters at the end of the generation prompt | chat models; every run in the results |

Both use the same head and letter readout. The template must be the same for training and evaluation: `TEMPLATE=...` for `run_jeff_experiment.sh`, `--template` for `eval_decision_suite.sh`. The SageMaker server and the Trainium client read it from the checkpoint's `args.json`.

On 40 validation questions, zero-shot Gemma-4-31B-it is right 0.40 of the time with the bare template and 0.82 with the chat template.

## Readout heads

`generic_decision` builds one of four heads, chosen with `SWIFT_DECISION_HEAD` at training time. Evaluation reads the head type from the adapter's `scoring_head.json` (`head_type`; absent means `letter`), and loading an adapter under another head fails.

| `SWIFT_DECISION_HEAD` | Head | Trainable parameters |
|---|---|---|
| `letter` (default) | the letter readout above: (log P(letter) + b_kind,slot) / T_kind | 54 biases |
| `letter_nobias` | the same, with the biases fixed at zero (an ablation) | none |
| `letter16` | the letter head with 16 slots (A–P), Jeff's slot count. At evaluation a choice question with more than 16 options is answered in groups of at most 16 plus a final question over the group winners (`scripts/predict_decision_sets.py`) | 34 biases |
| `jeff` | Jeff's residual head ([jeff-serve](https://github.com/j-geuter/jeff-serve) `src/jeff/head.py`): z = letter logits + A·(h − μ)/σ + b. h is the final hidden state at the last prompt token; A (26 × d) and b start at zero, so training starts exactly at the letter readout. μ and σ are computed once on the first 6 training forwards of every rank (all-reduced), and the correction is off until then. One slot per letter, shared by every question type | 26·(d + 1) |
| `pointer` | strands-decider's pointer head (`PointerHead`): a LayerNorm, then a scaled dot product between a 256-d query from the last prompt token and a 256-d key from each option's last token. In `generic_decision_chat` that token holds the closing brace of the option's JSON entry. Randomly initialised, so there is no letter prior; no cap on the option count in principle (the template still letters at most 26) | 2·256·(d + 1) + 2d |

All four keep the per-type temperatures and the losses unchanged. They run in fp32 and are never LoRA-wrapped (`all-linear` skips `scoring_head`). `SWIFT_HEAD_LR` gives the head's parameters their own learning rate, as one extra optimizer group on the same schedule; strands-decider uses 1e-3 for its randomly initialised head. Without it the head trains at the LoRA rate, where Jeff's correction barely moves (|A| ≈ 5e-4 after 1500 steps at 1e-4).

The `jeff` and `pointer` heads read hidden states, not only letter logits. `ScoringModelLoader._positions_forward` passes the readout (and option) positions to the base model as `logits_to_keep` and captures lm_head's input there with a forward hook. No full-sequence logits or hidden states are kept.

## What was changed in ms-swift

The vendored `ms-swift/` is upstream commit `5c7f3ae` plus the changes below. They affect only `generic_decision`, except the last-token readout, which every letter-head (JEV) model uses and which gives the same outputs. Clef and OmniJev are unchanged.

| File | Change |
|---|---|
| `swift/model/decision_head.py` | `JevVerbalizerHead.from_tokenizer` (used only by `generic_decision`) reads letters for every kind, A–Z. Before, choice read `A`–`P`, noul read `false`/`true` and score read `0`–`5` |
| `swift/template/templates/decision.py` | `GenericDecisionTemplate` letters the options of every kind, not only choice |
| `swift/dataset/preprocessor/decision.py` | `GenericDecisionPreprocessor` keeps a record's own noul and score option texts. The canonical `false/true` and `0..5` are only the defaults when a record has none |
| `swift/model/models/decision.py` | `GenericDecisionLoader` always loads the tokenizer. Qwen3.5 checkpoints ship a multimodal processor, which `get_template` cannot use |
| `swift/model/models/decision.py`, `swift/model/decision_head.py` | **Last-token readout.** `JevVerbalizerHead` sets `reads_last_token`, and `ScoringModelLoader._last_token_forward` passes each question's readout position to the base model as `logits_to_keep`. `lm_head` (plus Gemma's final logit softcapping) then runs only there, giving `[questions, vocab]` instead of `[batch, seq_len, vocab]` logits, and no hidden states are kept. The probabilities are unchanged: `tests/test_last_token_readout.py`, and bit-identical OpenDecisions predictions for the trained Qwen3.5-2B and Gemma-4-31B (chat) checkpoints |
| `docs/source_en/BestPractices/Decision.md` | describes the letter readout |
| `swift/template/templates/decision.py`, `swift/template/constant.py` | a second template, `generic_decision_chat` (see *Prompt templates* above) |
| `swift/model/decision_head.py`, `swift/model/models/decision.py`, `swift/template/templates/decision.py` | **Readout heads** (see *Readout heads* above): `JeffResidualHead`, `PointerOptionHead`, `JevVerbalizerHead.without_bias`, chosen with `SWIFT_DECISION_HEAD`; the hidden-state readout `_positions_forward`; the option-end positions of `generic_decision_chat` (`decision_meta['option_spans']`, only for the pointer head). Tests: `tests/test_decision_heads.py` |
| `swift/trainers/decision_trainer.py` | `SWIFT_HEAD_LR`: the head's own learning rate |
| `swift/utils/transformers_utils.py` | `find_all_linears` (`--target_modules all-linear`) skips `scoring_head` |
| `swift/callbacks/temperature_calibration.py` | `SWIFT_CALIBRATION_SCORE_LOSS` (`rps`, the default, `brier` or `nll`) selects the objective of the score kind's temperature; the global, choice and yes/no temperatures keep `SWIFT_CALIBRATION_LOSS` (Brier). The out-of-fold report adds score nRPS and the expected-level error \|E − gold\| / (K − 1), the error behind OpenDecisions' score competence (`tests/test_temperature_fit.py`) |

Everything else lives in this repository, outside ms-swift:

| File | Role |
|---|---|
| `scripts/jeff_to_swift.py`, `decision_records/swift_records.py` | convert DecisionBank and the evaluation sets into ms-swift decision records |
| `scripts/swift_decider_plugin.py` | `--external_plugins` file that registers the datasets `decider_train`, `decider_val` (from `data/jeff_swift`; the names are historical) and `opendecisions` |
| `scripts/train_swift_decision.sh`, `scripts/run_jeff_experiment.sh` | launch `swift sft` on every GPU inside the image; train and then evaluate |
| `scripts/eval_decision_suite.sh`, `scripts/predict_decision_sets.py`, `scripts/score_decision_sets.py` | the evaluation suite ([evaluation.md](evaluation.md)) |
| `scripts/predict_swift_decision.py` | OpenDecisions predictions in `score.py`'s format |
| `docker/Dockerfile` | the image for training and evaluation (verl + transformers 5.17 + the vendored ms-swift + flash-linear-attention) |
