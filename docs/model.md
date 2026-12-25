# Model: prompt, letter readout and the ms-swift changes

## How the model decides

Each question is one prompt. **Every option is written behind a letter**, for all three question types. ms-swift's bare decision layout:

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

One forward pass. At the last token the head takes the log-probabilities of the option letters, adds the kind's trainable biases and divides by the kind's fitted temperature:

$$p = \mathrm{softmax}_{\text{options}}\big((\log P(\text{letter}) + b_{\text{kind}}) / T_{\text{kind}}\big)$$

| Kind | Options | Order |
|---|---|---|
| `choice` | 2–26 | as given (shuffled once per question in the training data) |
| `noul` (yes/no) | 2 | false first, then true (`A) no …`, `B) yes …`) |
| `score` | 2–26 levels | lowest first (`A) 0: …`, `B) 1: …`) |

## Prompt templates

| `--template` | Prompt | Use |
|---|---|---|
| `generic_decision` (default) | the bare layout above, no chat template | base (non-chat) models |
| `generic_decision_chat` | SemIf's chat prompt: a fixed system message ("Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. Respond with only its uppercase letter…") and a user turn `{"evidence", "criterion", "options": [{"letter", "description"}]}`, rendered with the model's chat template, thinking off (Qwen: `<think>\n\n</think>`; Gemma 4: an empty thought channel). The head reads the letters at the end of the generation prompt | chat models; every run in the results |

Both use the same head. **The template is part of the model:** train, evaluate and serve with the same one (`TEMPLATE=...` for `run_jeff_experiment.sh`, `--template` for `eval_decision_suite.sh`). The evaluation, the SageMaker server and the Trainium client read it from the checkpoint's `args.json`.

On 40 validation questions, zero-shot Gemma-4-31B-it is right 0.40 of the time with the bare template and 0.82 with the chat template.

## Readout heads

`generic_decision` builds one of five heads, chosen with `SWIFT_DECISION_HEAD` at training time. Evaluation reads the type from `head_type` in the adapter's `scoring_head.json` (absent means `letter`); loading an adapter under another head fails.

| `SWIFT_DECISION_HEAD` | Head | Trainable parameters |
|---|---|---|
| `letter` (default) | the letter readout above: (log P(letter) + b_kind,slot) / T_kind | 54 biases |
| `letter_nobias` | the same, biases fixed at zero (an ablation) | none |
| `letter16` | 16 slots (A–P), Jeff's slot count; wider choice questions are answered in groups of at most 16 | 34 biases |
| `jeff` | Jeff's residual head ([jeff-serve](https://github.com/j-geuter/jeff-serve) `src/jeff/head.py`): z = letter logits + A·(h − μ)/σ + b, h the final hidden state at the last prompt token. A (26 × d) and b start at zero, so training starts at the letter readout. μ and σ come from the first 6 training forwards of every rank (all-reduced); the correction is off until then. One slot per letter, shared by all question types | 26·(d + 1) |
| `pointer` | strands-decider's `PointerHead`: a LayerNorm, then a scaled dot product between a 256-d query from the last prompt token and a 256-d key from each option's last token (in `generic_decision_chat`, the closing brace of its JSON entry). Randomly initialised (no letter prior); no option cap in principle, though the template letters at most 26 | 2·256·(d + 1) + 2d |

All heads keep the per-type temperatures and the losses, run in fp32 and are never LoRA-wrapped (`all-linear` skips `scoring_head`). `SWIFT_HEAD_LR` puts the head in its own optimizer group with its own learning rate on the same schedule; strands-decider uses 1e-3 for its randomly initialised head. Without it the head trains at the LoRA rate, where Jeff's correction barely moves (|A| ≈ 5e-4 after 1500 steps at 1e-4).

The `jeff` and `pointer` heads read hidden states: `ScoringModelLoader._positions_forward` passes the readout (and option) positions to the base model as `logits_to_keep` and captures lm_head's input there with a forward hook. No full-sequence logits or hidden states are kept.

## What was changed in ms-swift

`scripts/fetch_ms_swift.sh` downloads ms-swift at upstream commit `5c7f3ae` into `ms-swift/` and applies `patches/ms-swift-5c7f3ae.patch`, which holds the changes below. Only `generic_decision` is affected, except the last-token readout, which every letter-head (JEV) model uses and which gives the same outputs. Clef and OmniJev are unchanged.

| File | Change |
|---|---|
| `swift/model/decision_head.py` | `JevVerbalizerHead.from_tokenizer` (only used by `generic_decision`) reads letters A–Z for every kind; before, choice read `A`–`P`, noul `false`/`true`, score `0`–`5` |
| `swift/template/templates/decision.py` | `GenericDecisionTemplate` letters the options of every kind, not only choice |
| `swift/dataset/preprocessor/decision.py` | `GenericDecisionPreprocessor` keeps a record's own noul and score option texts; `false/true` and `0..5` are only defaults |
| `swift/model/models/decision.py` | `GenericDecisionLoader` always loads the tokenizer (Qwen3.5 ships a multimodal processor that `get_template` cannot use) |
| `swift/model/models/decision.py`, `swift/model/decision_head.py` | **Last-token readout.** `JevVerbalizerHead` sets `reads_last_token`; `ScoringModelLoader._last_token_forward` passes each question's readout position as `logits_to_keep`, so `lm_head` (plus Gemma's final logit softcapping) gives `[questions, vocab]` instead of `[batch, seq_len, vocab]` logits and no hidden states are kept. Probabilities unchanged: `tests/test_last_token_readout.py`, and bit-identical OpenDecisions predictions for the trained Qwen3.5-2B and Gemma-4-31B (chat) checkpoints |
| `docs/source_en/BestPractices/Decision.md` | describes the letter readout |
| `swift/template/templates/decision.py`, `swift/template/constant.py` | the `generic_decision_chat` template |
| `swift/model/decision_head.py`, `swift/model/models/decision.py`, `swift/template/templates/decision.py` | the readout heads `JeffResidualHead`, `PointerOptionHead`, `JevVerbalizerHead.without_bias`; `_positions_forward`; the option-end positions of `generic_decision_chat` (`decision_meta['option_spans']`, pointer head only). Tests: `tests/test_decision_heads.py` |
| `swift/trainers/decision_trainer.py` | `SWIFT_HEAD_LR` |
| `swift/utils/transformers_utils.py` | `find_all_linears` (`--target_modules all-linear`) skips `scoring_head` |
| `swift/callbacks/temperature_calibration.py` | `SWIFT_CALIBRATION_SCORE_LOSS` (`rps`, the default, `brier` or `nll`) sets the score temperature's objective; the global, choice and yes/no temperatures keep `SWIFT_CALIBRATION_LOSS` (Brier). The out-of-fold report adds score nRPS and the expected-level error \|E − gold\| / (K − 1), the error behind OpenDecisions' score competence (`tests/test_temperature_fit.py`) |

Everything else lives outside ms-swift: the data conversion ([data.md](data.md)), the training launchers and `docker/Dockerfile` ([training.md](training.md)), and the evaluation suite ([evaluation.md](evaluation.md)). `scripts/swift_decider_plugin.py` is the `--external_plugins` file that registers the datasets `decider_train`, `decider_val` (from `data/jeff_swift`; the names are historical) and `opendecisions`. `scripts/predict_swift_decision.py` writes OpenDecisions predictions in `score.py`'s format.
