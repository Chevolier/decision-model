# Data

Training uses Jeff's public DecisionBank ([Geuter et al., arXiv 2610.17205](https://arxiv.org/abs/2610.17205)). `scripts/fetch_jeff_data.sh` downloads everything, every source pinned to a revision (about 1.9 GB), and `scripts/jeff_to_swift.py` converts it into ms-swift decision records:

```bash
scripts/fetch_jeff_data.sh                    # all steps: train, eval, decider, val, sample
scripts/fetch_jeff_data.sh train              # or one step
python3 scripts/jeff_to_swift.py --out data/jeff_swift              # train.jsonl, val.jsonl, val_hard.jsonl, eval/*.jsonl
python3 scripts/jeff_to_swift.py --out data/jeff_swift --train_only # train and val only (enough for training)
```

`val` needs `train`. The `decider` step needs a local build of decider's data (below), and `sample` needs `eval` and `decider`.

## Training and validation

| Role | Source | Rows |
|---|---|---:|
| Train | `data/train/DecisionBank/data/DecisionBank-260k/`, the Jeff 1.1 training file | 261,561 |
| Validation and temperature fit | `data/val/DecisionBank-heldout/val.jsonl` | 3,884 |

- **Targets** are soft: DecisionBank's `target_distribution` is half the original label and half Qwen3.8-27B's distribution (Jeff 1.1).
- **Validation.** Jeff's validation set is not released. `scripts/make_jeff_val.py` samples 3,884 rows of DecisionBank-625k that are not in the 260k, from groups (`group_id`) with no row in it, stratified by part × question type in the 260k's proportions (seed 0). It is clean only when training on DecisionBank-260k.
- **Licences.** DecisionBank rows keep their sources' terms, and several are non-commercial; see `data/train/DecisionBank/README.md`.

## Evaluation sets

After conversion, everything is in `data/jeff_swift/eval/` and `data/jeff_swift/extra/`:

| Set | Rows | Notes |
|---|---:|---|
| `opendecisions` | 2,352 | [OpenDecisions](https://huggingface.co/datasets/jgeuter/OpenDecisions); scored with its official `score.py` |
| `jevbench_public` | 231 | JevBench's public items (easy 48, standard 72, hard 111), scored with the same `score.py` |
| `trec`, `cb`, `wanli`, `semif_authored`, `semif_perturbations` | 500, 56, 256, 144, 108 | the paper's held-out decision sets (WANLI rebuilt by `scripts/build_wanli256.py`) |
| `decider_heldout` | 7,800 | stratified sample of decider's 28 held-out tasks (286–287 per task) |
| `boolq`, `mmlu`, `mmlu_pro`, `arc_challenge`, `winogrande`, `sciq` | 500, 1,200, 800, 600, 500, 400 | knowledge samples at the paper's sizes (`scripts/sample_eval_sets.py`, seed 0) |
| `val_hard` | 3,000 | hard DecisionBank rows not in the 260k (`scripts/make_hard_calibration.py`), for comparing temperature fits |
| `extra/decider_heldout_rest` | 3,750 | decider held-out rows not in the 7,800 sample (`scripts/make_decider_calibration.py`): the calibration set behind the `decider_temperature` case |

The paper's own samples are not published, so ours have the same sizes, not the same items. Not available: the TypeSafe example set, the synthetic held-out sets, the OpenDecisions pilot and JevBench's sealed items.

**decider's held-out tasks** come from the vendored [decider](https://github.com/Mapika/decider) 1.10.0, which downloads and converts about 95 public datasets (CPU and internet only, about 20 minutes):

```bash
scripts/build_decider_data.sh data/decider       # data/decider/mixture_full.pkl
scripts/fetch_jeff_data.sh decider               # -> data/eval/decider_heldout/
```

**DecisionPivot** is downloaded separately and converted with `scripts/decisionpivot.py` ([evaluation.md](evaluation.md#decisionpivot)).

## Record format

ms-swift decision records, one question per record after fan-out:

```json
{"id": "...", "state": "text, or a JSON object serialised as decider does",
 "questions": [{"kind": "choice", "question": "Which option is correct?", "options": ["stem", "leaf", "flower", "root"],
                "gold": [0.0, 0.9, 0.1, 0.0]}]}
```

`kind` is `choice`, `noul` (yes/no; options ordered no, yes) or `score` (levels ordered lowest first). `gold` is an option index or a distribution over the options. `decision_records/swift_records.py` converts Jev / OpenDecisions items into this format with decider's Jev mapping, so evaluation prompts match training prompts.
