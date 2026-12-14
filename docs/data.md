# Data

Training uses Jeff's public DecisionBank ([Geuter et al., arXiv 2610.17205](https://arxiv.org/abs/2610.17205)). `scripts/fetch_jeff_data.sh` downloads everything (about 1.9 GB, every source pinned to a revision) and `scripts/jeff_to_swift.py` converts it into ms-swift decision records:

```bash
scripts/fetch_jeff_data.sh                    # all steps: train, eval, val, sample
scripts/fetch_jeff_data.sh train              # or one step
python3 scripts/jeff_to_swift.py --out data/jeff_swift              # train.jsonl, val.jsonl, val_hard.jsonl, eval/*.jsonl
python3 scripts/jeff_to_swift.py --out data/jeff_swift --train_only # train and val only (enough for training)
```

`val` needs `train`, and `sample` needs `eval`.

## Training and validation

| Role | Source | Rows |
|---|---|---:|
| Train | `data/train/DecisionBank/data/DecisionBank-260k/`, the Jeff 1.1 training file | 261,561 |
| Validation and temperature fit | `data/val/DecisionBank-heldout/val.jsonl` | 3,884 |

- **Targets** are soft: DecisionBank's `target_distribution` is half the original label and half Qwen3.8-27B's distribution (Jeff 1.1).
- **Validation.** Jeff's validation set is not released. `scripts/make_jeff_val.py` samples DecisionBank-625k rows from groups (`group_id`) with no row in the 260k, stratified by part × question type in the 260k's proportions (seed 0). It is clean only when training on DecisionBank-260k.
- **Licences.** DecisionBank rows keep their sources' terms; several are non-commercial. See `data/train/DecisionBank/README.md`.

## Evaluation sets

After conversion, in `data/jeff_swift/eval/` (the calibration set is in `data/jeff_swift/extra/`):

| Set | Rows | Notes |
|---|---:|---|
| `opendecisions` | 2,352 | [OpenDecisions](https://huggingface.co/datasets/jgeuter/OpenDecisions); scored with its official `score.py` |
| `jevbench_public` | 231 | JevBench's public items (easy 48, standard 72, hard 111), scored with the same `score.py` |
| `trec`, `cb`, `wanli`, `semif_authored`, `semif_perturbations` | 500, 56, 256, 144, 108 | the paper's held-out decision sets: TREC and CB in decider's wording, options shuffled per row (seed = row index); WANLI rebuilt by `scripts/build_wanli256.py` |
| `boolq`, `mmlu`, `mmlu_pro`, `arc_challenge`, `winogrande`, `sciq` | 500, 1,200, 800, 600, 500, 400 | knowledge samples at the paper's sizes (`scripts/sample_eval_sets.py`, seed 0) |
| `val_hard` | 3,000 | hard DecisionBank rows not in the 260k (`scripts/make_hard_calibration.py`), for comparing temperature fits |

The paper's samples are unpublished, so ours match its sizes, not its items. Not available: the TypeSafe example set, the synthetic held-out sets, the OpenDecisions pilot and JevBench's sealed items.

**DecisionPivot** is downloaded and converted separately ([evaluation.md](evaluation.md#decisionpivot)). Its items are for evaluation only.

### Calibration set

`extra/decider_heldout_rest.jsonl` (3,750 rows, 3,300 of them choice questions) is where the reported choice temperature is fitted (`decider_temperature`, [evaluation.md](evaluation.md#temperature-cases)): 150 rows (seed 0) from each of 25 held-out tasks of [decider](https://github.com/Mapika/decider) 1.10.0, excluding tasks that are evaluation sets here (TREC, SciQ, CB) and the rows of an earlier 7,800-row evaluation sample. The trained models are overconfident on these tasks, as on OpenDecisions' hard tier, but not on DecisionBank's validation rows.

It needs decider's data pipeline (about 95 public datasets), which is no longer vendored. To rebuild it, check out commit `8a446e6` (the last one with `decider/`) and run `scripts/build_decider_data.sh`, `scripts/fetch_jeff_data.sh decider sample` and `scripts/make_decider_calibration.py` there. decider does not pin dataset revisions, so a rebuild can differ slightly.

## Record format

ms-swift decision records, one question per record after fan-out:

```json
{"id": "...", "state": "text, or a JSON object serialised compactly",
 "questions": [{"kind": "choice", "question": "Which option is correct?", "options": ["stem", "leaf", "flower", "root"],
                "gold": [0.0, 0.9, 0.1, 0.0]}]}
```

`kind` is `choice`, `noul` (yes/no; options ordered no, yes) or `score` (levels lowest first); see [model.md](model.md#how-the-model-decides). `gold` is an option index or a distribution over the options. `decision_records/swift_records.py` converts Jev / OpenDecisions items into this format with decider's Jev mapping (`decision_records/jev_mapping.py`, copied from decider 1.10.0), so evaluation and serving prompts match training prompts.
