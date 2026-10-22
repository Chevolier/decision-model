# Data: decider's mixture as ms-swift decision records

Data preparation needs only a CPU, internet access and about 3 GB of disk (plus the Hugging Face cache). `$PY` is a Python with this repository's requirements (or `docker run … strands-decider:latest python`), and `$MOUNT` is the EFS root.

## Build decider's mixture

This takes about 20 minutes on 16 CPUs.

```bash
PY=$MOUNT/envs/decider/bin/python HF_HOME=$MOUNT/hf_cache scripts/build_decider_data.sh data/decider
```

It writes:
- `data/decider/tasks.pkl`: about 0.97M converted examples from about 100 registered tasks.
- `data/decider/mixture_full.pkl`: the full mixture, **1,543,567 examples**. On top of the plain examples it adds wide label sets, padded and described options, JSON states, single-question views, isolated score levels, decider's teacher-written questions, routing, shell commands and 90k rule-based decisions.
- `data/decider/probes.pkl`: decider's evaluation probes.

Two tasks fail on our build, and neither matters for training: `games` needs `gymnasium`, and decider-4b's mixture had no game rows either; `trec_fine` is an evaluation-only probe. `contrastive` is 0 because `teacher_data/contrastive_pairs.jsonl` isn't in decider's repository.

## Convert it to ms-swift decision records

This takes about 40 seconds and 4 GB of RAM.

```bash
$PY scripts/decider_to_swift.py --mixture data/decider/mixture_full.pkl --out data/decider/swift
```

| File | Content (our build) |
|---|---|
| `train.jsonl` | 150,000 examples of the shuffled mixture: **192,680 questions** (choice 117,566 / noul 48,709 / score 26,405), with decider's 10% none-of-the-above augmentation |
| `val.jsonl` | 2,550 questions from the eval splits of in-task tasks. Used for the validation loss and the post-training temperature fit |
| `heldout.jsonl` | 840 questions from 28 held-out tasks (TREC, CB, PAWS, SciQ, BBC News, …), for testing |
| `stats.json` | counts per kind and dropped questions |

**Examples vs questions.** An *example* is one decider row: one state with **one or more questions** about it. decider packs several questions onto one state on purpose. For example:
- a teacher-written `custom` document carries up to 8 questions;
- `json_state+fmt` asks about several records of one JSON state;
- `helpsteer2` and `hate_speech_scales` ask several rating questions about the same text.

ms-swift's `GenericDecisionPreprocessor` **fans every example out into one training row per question**, so **150,000 examples become 192,680 question rows**, about 1.28 per example. Each row is one prompt and one forward pass, and the step budget (192 per step) counts these rows.

| Questions per example | 1 | 2 | 3 | 4 | 5 | 6–9 |
|---|---:|---:|---:|---:|---:|---:|
| train examples | 130,822 | 8,605 | 3,703 | 1,240 | 5,408 | 222 |
| val examples | 1,770 | 120 | 30 | — | 90 | — |

Every held-out example has exactly one question.

**Dataset names** are decider's task names. Suffixes mark decider's format variants of the same source:
- `+fmt`: re-rendered variants, such as a question asked alone, a reordered subset of questions, or the state wrapped as JSON.
- `+iso`: "isolated" rows, where each score level, or each option of some choice questions, becomes its own yes/no question.
- The plain name also covers decider's wide, padded and described option-list variants.

The tables below merge the variants under their source (183 task names → 67 public sources + 6 generated families). The `rules_*` families are merged as `rules`. Counts are for our build (seed 0).

<details>
<summary><b>Train / val per public dataset</b> (126,056 train examples, 159,027 questions)</summary>

| Public dataset | train examples | train questions | of which +fmt / +iso questions | kinds (noul / choice / score) | val examples | val questions |
|---|---:|---:|---:|---:|---:|---:|
| `helpsteer2` | 7,173 | 15,389 | 975 / 4,694 | 4,694 / 1,085 / 9,610 | 30 | 150 |
| `hate_speech_scales` | 6,767 | 15,147 | 903 / 4,299 | 4,299 / 1,102 / 9,746 | 30 | 150 |
| `support_tickets` | 3,064 | 7,747 | 1,571 / 347 | 347 / 7,400 / 0 | 30 | 90 |
| `civil_comments` | 1,572 | 6,843 | 968 / 0 | 6,673 / 170 / 0 | 30 | 150 |
| `bias_in_bios` | 3,298 | 6,227 | 2,247 / 0 | 0 / 6,227 / 0 | 30 | 60 |
| `bitext_support` | 3,264 | 6,138 | 2,424 / 0 | 0 / 6,138 / 0 | 30 | 60 |
| `helpsteer3_pref` | 3,274 | 3,274 | 5 / 1,352 | 1,352 / 193 / 1,729 | 30 | 30 |
| `dbpedia` | 2,910 | 2,910 | 965 / 0 | 0 / 2,910 / 0 | 30 | 30 |
| `liar2` | 2,885 | 2,885 | 4 / 1,070 | 1,070 / 213 / 1,602 | 30 | 30 |
| `go_emotions` | 2,868 | 2,868 | 885 / 0 | 0 / 2,868 / 0 | 30 | 30 |
| `prosocial_safety` | 2,830 | 2,830 | 14 / 943 | 943 / 196 / 1,691 | 30 | 30 |
| `amazon_stars` | 2,561 | 2,561 | 332 / 218 | 218 / 2,343 / 0 | 30 | 30 |
| `ag_news` | 2,476 | 2,476 | 332 / 191 | 191 / 2,285 / 0 | 30 | 30 |
| `yelp` | 2,465 | 2,465 | 279 / 229 | 229 / 2,236 / 0 | 30 | 30 |
| `tweet_sentiment` | 2,433 | 2,433 | 331 / 154 | 154 / 2,279 / 0 | 30 | 30 |
| `mnli` | 2,419 | 2,419 | 310 / 174 | 174 / 2,245 / 0 | 30 | 30 |
| `snli` | 2,372 | 2,372 | 297 / 132 | 132 / 2,240 / 0 | 30 | 30 |
| `hate_offensive` | 2,362 | 2,362 | 310 / 128 | 128 / 2,234 / 0 | 30 | 30 |
| `clinc_oos` | 2,353 | 2,353 | 913 / 0 | 0 / 2,353 / 0 | 30 | 30 |
| `fever` | 2,352 | 2,352 | 286 / 141 | 141 / 2,211 / 0 | 30 | 30 |
| `glaive_tools` | 2,301 | 2,301 | 7 / 300 | 300 / 2,001 / 0 | 30 | 30 |
| `yahoo_topics` | 2,224 | 2,224 | 324 / 0 | 0 / 2,224 / 0 | 30 | 30 |
| `agenttraj` | 2,143 | 2,143 | 10 / 197 | 197 / 1,946 / 0 | 30 | 30 |
| `medmcqa` | 2,123 | 2,123 | 5 / 172 | 172 / 1,951 / 0 | 30 | 30 |
| `hellaswag` | 2,106 | 2,106 | 10 / 158 | 158 / 1,948 / 0 | 30 | 30 |
| `qqp` | 2,095 | 2,095 | 102 / 0 | 2,054 / 41 / 0 | 30 | 30 |
| `qnli` | 2,087 | 2,087 | 95 / 0 | 2,043 / 44 / 0 | 30 | 30 |
| `multirc` | 2,068 | 2,068 | 106 / 0 | 2,015 / 53 / 0 | 30 | 30 |
| `sst2` | 2,045 | 2,045 | 94 / 0 | 0 / 2,045 / 0 | 30 | 30 |
| `massive_intent` | 2,028 | 2,028 | 902 / 0 | 0 / 2,028 / 0 | 30 | 30 |
| `insincere_questions` | 2,023 | 2,023 | 100 / 0 | 0 / 2,023 / 0 | 30 | 30 |
| `ultrafeedback_pref` | 2,023 | 2,023 | 6 / 0 | 0 / 2,023 / 0 | 30 | 30 |
| `enron_spam` | 2,020 | 2,020 | 95 / 0 | 0 / 2,020 / 0 | 30 | 30 |
| `mmlu` | 2,020 | 2,020 | 7 / 96 | 96 / 1,923 / 1 | 30 | 30 |
| `race` | 2,000 | 2,000 | 6 / 65 | 65 / 1,934 / 1 | 30 | 30 |
| `msmarco_rel` | 1,995 | 1,995 | 96 / 0 | 1,941 / 54 / 0 | 30 | 30 |
| `imdb` | 1,975 | 1,975 | 112 / 0 | 0 / 1,975 / 0 | 30 | 30 |
| `emotion` | 1,957 | 1,957 | 266 / 223 | 223 / 1,734 / 0 | 30 | 30 |
| `winogrande` | 1,916 | 1,916 | 6 / 0 | 0 / 1,916 / 0 | 30 | 30 |
| `newsgroups` | 1,902 | 1,902 | 854 / 0 | 0 / 1,902 / 0 | 30 | 30 |
| `shp` | 1,868 | 1,868 | 7 / 0 | 0 / 1,868 / 0 | 30 | 30 |
| `banking77` | 1,829 | 1,829 | 837 / 0 | 0 / 1,829 / 0 | 30 | 30 |
| `piqa` | 1,607 | 1,607 | 6 / 0 | 0 / 1,607 / 0 | 30 | 30 |
| `toxic_chat` | 726 | 1,344 | 344 / 0 | 1,252 / 92 / 0 | 30 | 60 |
| `tweet_offensive` | 1,249 | 1,249 | 89 / 0 | 0 / 1,249 / 0 | 30 | 30 |
| `hh_rlhf` | 1,145 | 1,145 | 4 / 0 | 0 / 1,145 / 0 | 30 | 30 |
| `toolace` | 1,134 | 1,134 | 10 / 161 | 161 / 973 / 0 | 30 | 30 |
| `commonsense_qa` | 1,099 | 1,099 | 2 / 115 | 115 / 984 / 0 | 30 | 30 |
| `sst5` | 1,079 | 1,079 | 183 / 98 | 98 / 981 / 0 | 30 | 30 |
| `medqa` | 1,068 | 1,068 | 1 / 89 | 89 / 979 / 0 | 30 | 30 |
| `boolq` | 1,013 | 1,013 | 109 / 0 | 960 / 53 / 0 | 30 | 30 |
| `tweet_hate` | 969 | 969 | 101 / 0 | 913 / 56 / 0 | 30 | 30 |
| `qasc` | 937 | 937 | 5 / 158 | 158 / 779 / 0 | 30 | 30 |
| `cola` | 911 | 911 | 96 / 0 | 0 / 911 / 0 | 30 | 30 |
| `stsb` | 870 | 870 | 1 / 337 | 337 / 49 / 484 | 0 | 0 |
| `subjectivity` | 867 | 867 | 84 / 0 | 0 / 867 / 0 | 30 | 30 |
| `mind2web` | 659 | 659 | 1 / 100 | 100 / 559 / 0 | 30 | 30 |
| `wic` | 607 | 607 | 92 / 0 | 564 / 43 / 0 | 30 | 30 |
| `counterfactual` | 605 | 605 | 95 / 0 | 563 / 42 / 0 | 30 | 30 |
| `sms_spam` | 532 | 532 | 86 / 0 | 0 / 532 / 0 | 30 | 30 |
| `openbookqa` | 518 | 518 | 2 / 46 | 46 / 472 / 0 | 30 | 30 |
| `tweet_emotion` | 454 | 454 | 128 / 27 | 27 / 427 / 0 | 30 | 30 |
| `mrpc` | 451 | 451 | 89 / 0 | 403 / 48 / 0 | 30 | 30 |
| `wiki_qa` | 417 | 417 | 97 / 0 | 378 / 39 / 0 | 30 | 30 |
| `arc` | 342 | 342 | 1 / 21 | 21 / 321 / 0 | 30 | 30 |
| `rte` | 319 | 319 | 94 / 0 | 0 / 319 / 0 | 30 | 30 |
| `copa` | 32 | 32 | 0 / 0 | 0 / 32 / 0 | 30 | 30 |
| **subtotal** | **126,056** | **159,027** | 20,118 / 16,435 | 36,194 / 97,969 / 24,864 | **1,980** | **2,490** |

</details>

<details>
<summary><b>Train / val per teacher-written or generated set</b> (23,944 train examples, 33,653 questions)</summary>

These are decider's `teacher_data/` (custom questions, routing, shell commands, situations written by Qwen3.5-27B) and its programmatic families: `rules`, with exact labels, and `json_state`, multi-record JSON states built from the public sets. `custom`, `routing`, `commands`, `rules` and `json_state` have no val split. decider evaluates their held-out domains in `probes.pkl` instead.

| Teacher-written / generated | train examples | train questions | of which +fmt / +iso questions | kinds (noul / choice / score) | val examples | val questions |
|---|---:|---:|---:|---:|---:|---:|
| `json_state` | 4,827 | 11,846 | 11,846 / 0 | 1,686 / 9,480 / 680 | 0 | 0 |
| `custom` | 7,635 | 9,732 | 3,882 / 5,850 | 7,234 / 1,637 / 861 | 0 | 0 |
| `rules` | 8,903 | 8,903 | 0 / 0 | 2,195 / 6,708 / 0 | 0 | 0 |
| `routing` | 1,532 | 1,532 | 951 / 581 | 581 / 951 / 0 | 0 | 0 |
| `commands` | 868 | 1,319 | 1,319 / 0 | 653 / 666 / 0 | 0 | 0 |
| `synth` | 179 | 321 | 39 / 14 | 166 / 155 / 0 | 30 | 60 |
| **subtotal** | **23,944** | **33,653** | 18,037 / 6,445 | 12,515 / 19,597 / 1,541 | **30** | **60** |

</details>

<details>
<summary><b>Held-out tasks</b> (<code>heldout.jsonl</code>: 840 questions, never trained on)</summary>

| Held-out task | examples | questions | kinds (noul / choice / score) |
|---|---:|---:|---:|
| `abstain_probe` | 30 | 30 | 0 / 30 / 0 |
| `ade` | 30 | 30 | 30 / 0 / 0 |
| `arena_pref` | 30 | 30 | 0 / 30 / 0 |
| `bbc_news` | 30 | 30 | 0 / 30 / 0 |
| `cb` | 30 | 30 | 0 / 30 / 0 |
| `cr_reviews` | 30 | 30 | 0 / 30 / 0 |
| `dbpedia_l2` | 30 | 30 | 0 / 30 / 0 |
| `dbpedia_l3` | 30 | 30 | 0 / 30 / 0 |
| `dolly_category` | 30 | 30 | 0 / 30 / 0 |
| `fin_phrasebank` | 30 | 30 | 0 / 30 / 0 |
| `fin_sentiment` | 30 | 30 | 0 / 30 / 0 |
| `hermes_tools` | 30 | 30 | 0 / 30 / 0 |
| `hwu64` | 30 | 30 | 0 / 30 / 0 |
| `massive_scenario` | 30 | 30 | 0 / 30 / 0 |
| `offtopic_probe` | 30 | 30 | 0 / 30 / 0 |
| `paws` | 30 | 30 | 30 / 0 / 0 |
| `pubmedqa` | 30 | 30 | 0 / 30 / 0 |
| `quality` | 30 | 30 | 0 / 30 / 0 |
| `quality_full` | 30 | 30 | 0 / 30 / 0 |
| `reward_bench` | 30 | 30 | 0 / 30 / 0 |
| `sciq` | 30 | 30 | 0 / 30 / 0 |
| `social_iqa` | 30 | 30 | 0 / 30 / 0 |
| `strategyqa` | 30 | 30 | 30 / 0 / 0 |
| `student_questions` | 30 | 30 | 0 / 30 / 0 |
| `trec` | 30 | 30 | 0 / 30 / 0 |
| `truthfulqa` | 30 | 30 | 0 / 30 / 0 |
| `tweet_irony` | 30 | 30 | 0 / 30 / 0 |
| `xstory_cloze` | 30 | 30 | 0 / 30 / 0 |
| **total** | **840** | **840** | |

</details>

Conversion rules (`decision_records/swift_records.py`):
- **Kinds:** a no/yes or false/true pair becomes `noul`, reordered false first. Ascending `i: …` levels (decider's scale form) become `score`. Everything else is `choice`.
- **Choice options:** shuffled once per question. Lists over 26 are subsampled, always keeping the gold option and any abstain option.
- **Dropped:** questions without a gold answer, and scales over 26 levels.
- **One row per question.** Each record keeps all its questions, and ms-swift fans them out into one row each.

Prompt lengths with the Qwen3.5 tokenizer (2,000-row sample): median 126 tokens, mean 322, p90 605, p99 about 5,200, max about 9,900. 0.5% exceed 8,192 and are dropped (`--truncation_strategy delete`).

Use `--train_examples N` for a larger pool. 400 steps consume about 77k questions (see [training.md](training.md)).

## Check the data (optional)

```bash
DECIDER_SWIFT_DATA=data/decider/swift $PY - <<'EOF'
import importlib.util
spec = importlib.util.spec_from_file_location("p", "scripts/swift_decider_plugin.py"); spec.loader.exec_module(importlib.util.module_from_spec(spec))
from swift.dataset import load_dataset
ds, _ = load_dataset(["decider_train#5"], num_proc=1, split_dataset_ratio=0)
for r in ds: print(r["kinds"], r["questions"], r["options"], r["target_probs"])
EOF
$PY -m pytest -q tests/test_swift_records.py
```
