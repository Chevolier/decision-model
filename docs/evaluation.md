# Evaluation

## Validation and temperatures (during training)

`eval_loss` and `eval_acc` appear in `logging.jsonl` every 100 steps. The temperature-calibration lines at the end give accuracy, ECE, Brier and NLL on `decider_val` before and after training.

## decider's held-out tasks

```bash
CK=checkpoints/qwen35_9b_decision_lora32/v0-<date>/checkpoint-400
docker run --rm --gpus '"device=0"' -v $MOUNT:$MOUNT -w $REPO -e USE_HF=1 strands-decider:latest \
  swift infer --model $MOUNT/Models/Qwen3.5-9B --model_type generic_decision --adapters $CK \
    --external_plugins scripts/swift_decider_plugin.py --val_dataset decider_heldout --metric acc \
    --max_batch_size 4 --result_path $CK/heldout_predictions.jsonl
```

`--max_batch_size 4` dates from before the last-token readout, when the head built full-vocabulary logits at every position and a batch of 32 ran out of memory. With logits only at the readout positions, the Qwen3.5-9B held-out run at `--max_batch_size 32` peaks at 110 GiB and takes 210 s on one B200, with the same accuracy (0.839). Larger models are not re-measured yet. Each result line has the per-option probabilities (`response: [{"index", "probs"}]`), and the log prints `{'acc': ...}`. For accuracy at the start, run the same command without `--adapters`.

## OpenDecisions (the selection metric)

```bash
# trained model (8 GPUs, one shard each)
scripts/eval_opendecisions.sh --model $MOUNT/Models/Qwen3.5-9B --adapters $CK \
    --out outputs/opendecisions/qwen35_9b_swift_lora32
# the same prompt and readout, zero-shot (no adapter), for comparison
scripts/eval_opendecisions.sh --model $MOUNT/Models/Qwen3.5-9B \
    --out outputs/opendecisions/qwen35_9b_swift_zeroshot
```

`scripts/predict_swift_decision.py` renders each item with decider's Jev mapping:
- choice options: `name: description`;
- noul options: `no: …` / `yes: …`, false first;
- score options: `i: description`.

It then runs ms-swift's `TransformersEngine`: the same template, head, trained biases and fitted temperatures as training. The script writes `predictions.jsonl`, `score.txt` / `score.json` (the official `score.py`: Capability, Intelligence, Calibration, TVD) and `breakdown.txt` (accuracy against confidence per type, family and tier).

- **Data:** download [OpenDecisions](https://huggingface.co/datasets/jgeuter/OpenDecisions) to `data/OpenDecisions/` (or pass `--data-dir`).
- **Template:** `--template generic_decision_chat` evaluates a model trained with the chat template; it must match training.
- **Options:** `--gpus N` sets the number of GPUs (one container and shard each), `--limit N` scores N evenly spaced items for a smoke test, `--image` overrides `strands-decider:latest`.
- **OpenDecisions is used for model selection only; never train on it or fit temperatures on it.**

Earlier zero-shot reference points (other prompts and predictors, since removed from the repository): Qwen3.5-9B with Quyet's State / Question / Options prompt scored 60.6 and with SemIf's prompt 59.1 (T = 1); Quyet-1.0-Large with its own prompt and temperatures scored 81.3. Jeff-1.0-Large reports 85.1 on the OpenDecisions leaderboard.

## Refitting temperatures after training

OpenDecisions scores a score question by its expected level E = Σ ℓ · p(ℓ). A temperature that spreads probability over neighbouring levels pulls E toward the middle of the scale, which costs competence even when the most likely level is right. The Brier fit, the default before RPS, did that: for Exp4 it chose T = 1.22 for score. Training now fits the score temperature by RPS. To refit a checkpoint trained before that change, predict `decider_val` and run `scripts/refit_temperature.py`:

```bash
docker run --rm --gpus '"device=0"' -v $MOUNT:$MOUNT -w $REPO -e USE_HF=1 strands-decider:latest \
  swift infer --model $MODEL --model_type generic_decision --adapters $CK ${TEMPLATE:+--template $TEMPLATE} \
    --external_plugins scripts/swift_decider_plugin.py --val_dataset decider_val --metric acc \
    --max_batch_size 8 --result_path $CK/val_predictions.jsonl
docker run --rm -v $MOUNT:$MOUNT -w $REPO strands-decider:latest \
  python scripts/refit_temperature.py --predictions $CK/val_predictions.jsonl --checkpoint $CK --score-loss rps --out $CK-rps
```

It prints accuracy, ECE, Brier, NLL, score nRPS and the expected-level error, for the served temperatures and for the refit (2-fold cross-validated). `$CK-rps` is the checkpoint with the new `scoring_head.json`; pass it as `--adapters` to evaluate. decider's held-out tasks have no score questions, so the score temperature can only be judged on `decider_val`, out of fold.

Refit results (score temperature fitted by RPS on `decider_val`; OpenDecisions evaluated once):

| Checkpoint | score T, Brier → RPS | decider_val score E-nMAE (out of fold) | OpenDecisions Capability | Intelligence | score competence / calibration |
|---|---|---|---|---|---|
| Exp4 Gemma-4-31B-it, chat | 1.224 → 1.075 | 0.1824 → 0.1785 | 81.2 → **82.1** | 73.0 → 73.7 | 57.3 / 85.4 → 59.5 / 88.4 |
| Exp1 Qwen3.5-9B, bare | 1.266 → 1.161 | 0.1869 → 0.1845 | 67.7 → 67.9 | 53.2 → 53.5 | 37.6 / 87.8 → 38.4 / 88.7 |
| Exp5 Qwen3.5-9B, chat | 1.110 → 1.001 | 0.1908 → 0.1882 | 67.0 → 67.2 | 54.4 → 54.7 | 40.5 / 89.7 → 41.4 / 90.1 |

Choice and yes/no are unchanged. The OpenDecisions numbers come from the saved predictions rescaled by the new temperatures (p ∝ p_old^(T_old / T_new)), which is exact up to float rounding.
