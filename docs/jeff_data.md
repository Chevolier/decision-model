# Jeff's data

The training, validation and evaluation data of Jeff ([Geuter et al., arXiv 2610.17205](https://arxiv.org/abs/2610.17205)), as far as it is public. `scripts/fetch_jeff_data.sh` downloads it, every source pinned to a revision (about 1.9 GB):

```bash
scripts/fetch_jeff_data.sh                 # train, eval, decider, val, sample
scripts/fetch_jeff_data.sh sample          # or one step
```

`decider` needs our local decider build (`data/decider/mixture_full.pkl`, from `scripts/build_decider_data.sh`). `val` needs `train`; `sample` needs `eval` and `decider`.

## What we use

| Role | File | Rows |
|---|---|---:|
| Train | `data/train/DecisionBank/data/DecisionBank-260k/` (the Jeff 1.1 training file) | 261,561 |
| Validation / temperatures | `data/val/DecisionBank-heldout/val.jsonl` | 3,884 |
| Eval | OpenDecisions, JevBench public, the held-out decision sets, the decider held-out and knowledge samples (below) | |

## Layout

| Path | Rows | Content |
|---|---:|---|
| `data/train/DecisionBank/data/DecisionBank-260k/` | 261,561 | **training set**: the Jeff 1.1 training file |
| `data/train/DecisionBank/data/DecisionBank-625k/` | 624,517 | the full DecisionBank, kept for reference; contains the 260k and the validation rows |
| `data/val/DecisionBank-heldout/val.jsonl` | 3,884 | **stand-in** for Jeff's unreleased validation set (below) |
| `data/eval/OpenDecisions` | 2,352 | link to `data/OpenDecisions` |
| `data/eval/JevBench-public/` | 231 | easy 48, standard (`original`) 72, hard 111 |
| `data/eval/heldout_decision/trec/test.jsonl` | 500 | TREC test |
| `data/eval/heldout_decision/cb/` | 56 | CommitmentBank validation (SuperGLUE) |
| `data/eval/heldout_decision/wanli/wanli256.jsonl` | 256 | SemIf's WANLI sample, rebuilt by `scripts/build_wanli256.py` |
| `data/eval/heldout_decision/semif_authored/` | 144 | SemIf's authored set |
| `data/eval/heldout_decision/semif_perturbations/` | 108 | SemIf's perturbation set |
| `data/eval/decider_heldout/heldout.jsonl` | 32,983 | every eval row of decider's 28 held-out tasks, decider records |
| `data/eval/decider_heldout/sample_7800.jsonl` | 7,800 | **stratified sample** of the above |
| `data/eval/knowledge/<set>/` | 32,783 | full eval splits: BoolQ val 3,270, MMLU test 14,042, MMLU-Pro test 12,032, ARC-Challenge test 1,172, WinoGrande-xl val 1,267, SciQ test 1,000 |
| `data/eval/knowledge/<set>/sample_<n>.jsonl` | 4,000 | **stratified samples** at the paper's sizes |
| `data/eval/sampling_stats.json` | | per-stratum counts of every sample |

## Validation set

Jeff's 3,884-question validation set is not released. `scripts/make_jeff_val.py` samples 3,884 rows of DecisionBank-625k that are not in the 260k, from groups (`group_id`) with no row in it. That leaves a pool of 280,742 rows. The sample is stratified by part × question type in the 260k's proportions, with largest-remainder rounding and seed 0. There are no ChaosNLI rows, because the 260k keeps that family whole. It is clean only when training on DecisionBank-260k.

## Evaluation samples

`scripts/sample_eval_sets.py`, seed 0. Each sample row is the source row plus `_index`, its row number in the full file.

| Set | Full | Sample | Stratified by | Allocation |
|---|---:|---:|---|---|
| decider held-out | 32,983 | 7,800 | task (28) | equal: 286–287 per task; CB (56) kept whole |
| BoolQ | 3,270 | 500 | answer (True / False) | proportional |
| MMLU | 14,042 | 1,200 | subject (57) | proportional (8–131 per subject) |
| MMLU-Pro | 12,032 | 800 | category (14) | proportional |
| ARC-Challenge | 1,172 | 600 | answer key | proportional |
| WinoGrande | 1,267 | 500 | answer (1 / 2) | proportional |
| SciQ | 1,000 | 400 | none (no category or fixed answer position) | simple random |

decider held-out uses equal allocation because the paper reports macro accuracy over tasks; proportional allocation would let the 1,500-row tasks dominate. The paper's own samples (7,800 items of 29 tasks; the knowledge seeds) are not published, so ours are the same size, not the same items. Our build has 28 held-out tasks, because `trec_fine` no longer downloads.

## Differences from the paper

- **Targets.** DecisionBank's `target_distribution` is 50% the original target and 50% Qwen3.8-27B (Jeff 1.1). Jeff 1.0 trained on the original targets alone, which are not published separately.
- **Validation and samples:** stand-ins of the same size, described above.
- **Not available, not used:** the TypeSafe example set (348), the synthetic held-out sets (468 with exact probabilities, 3,529 on held-out document domains), the 283-item OpenDecisions pilot, and JevBench's sealed items.

Licences: DecisionBank rows keep their sources' terms and several are non-commercial; see its card (`data/train/DecisionBank/README.md`).
