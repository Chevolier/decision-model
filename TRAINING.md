# Training a Qwen3.5-9B decision model with ms-swift

This guide trains **Qwen3.5-9B** into a Jev-style decision model on **decider's training mixture**:
- LoRA rank 32 with data-parallel training on every GPU of one host;
- ms-swift's `decision` task (`--model_type generic_decision`);
- a **letter readout for up to 26 options (A–Z)**.

It then evaluates the model on decider's held-out tasks and on OpenDecisions.

```
decider mixture ──► data/decider/swift/*.jsonl ──► swift sft (8 GPUs, LoRA r32) ──► checkpoint (LoRA + scoring head + temperatures)
                                                                                       └─► OpenDecisions / held-out tasks
```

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

### Prompt templates

| `--template` | Prompt | Use |
|---|---|---|
| `generic_decision` (default) | the bare layout above, with no chat template | Exp1–3 |
| `generic_decision_chat` | SemIf's chat prompt: a fixed system message ("Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. Respond with only its uppercase letter…"), then `{"evidence", "criterion", "options": [{"letter", "description"}]}` as the user turn, rendered with the model's chat template with thinking off (Qwen: `<think>\n\n</think>`; Gemma 4: an empty thought channel). The head reads the letters at the end of the generation prompt | chat models |

Both use the same head and letter readout. The template must be the same for training and evaluation:
- training: `--template generic_decision_chat`;
- `run_experiment.sh`: `TEMPLATE=generic_decision_chat`;
- OpenDecisions: `eval_opendecisions.sh --swift-template generic_decision_chat`;
- held-out tasks: `swift infer --template generic_decision_chat`.

On 40 validation questions, zero-shot Gemma-4-31B-it is right 0.40 of the time with the bare template and 0.82 with the chat template.

### What was changed in ms-swift

The vendored `ms-swift/` is upstream commit `5c7f3ae` plus the changes below (6 files, +82/−17 lines, also recorded in **`patches/ms-swift-letter-readout.patch`**). It affects only `generic_decision`; the JEV, Clef and OmniJev models are unchanged.

| File | Change |
|---|---|
| `swift/model/decision_head.py` | `JevVerbalizerHead.from_tokenizer` (used only by `generic_decision`) reads letters for every kind, A–Z. Before, choice read `A`–`P`, noul read `false`/`true` and score read `0`–`5` |
| `swift/template/templates/decision.py` | `GenericDecisionTemplate` letters the options of every kind, not only choice |
| `swift/dataset/preprocessor/decision.py` | `GenericDecisionPreprocessor` keeps a record's own noul and score option texts. The canonical `false/true` and `0..5` are only the defaults when a record has none |
| `swift/model/models/decision.py` | `GenericDecisionLoader` always loads the tokenizer. Qwen3.5 checkpoints ship a multimodal processor, which `get_template` cannot use |
| `docs/source_en/BestPractices/Decision.md` | describes the letter readout |
| `swift/template/templates/decision.py`, `swift/template/constant.py` | a second template, `generic_decision_chat` (see *Prompt templates* below) |

Everything else lives in this repository, outside ms-swift:

| File | Role |
|---|---|
| `scripts/build_decider_data.sh` | builds decider's mixture (download and convert its ~95 public datasets) |
| `scripts/decider_to_swift.py`, `decision_model/swift_records.py` | convert it into ms-swift decision records |
| `scripts/swift_decider_plugin.py` | `--external_plugins` file that registers `decider_train`, `decider_val`, `decider_heldout` and `opendecisions` |
| `scripts/train_swift_decision.sh` | launches `swift sft` on every GPU, inside the training image |
| `scripts/predict_swift_decision.py` | OpenDecisions predictions through ms-swift's own inference engine |
| `scripts/eval_opendecisions.sh --predictor swift` | sharded OpenDecisions evaluation and scoring |
| `docker/eval`, `docker/train` | the evaluation image, and the training image (evaluation image + patched ms-swift + flash-linear-attention) |

---

## 1. Environment

**Hardware.** One host with 8 NVIDIA GPUs of 80 GB or more (H100 / H200), the NVIDIA driver, Docker and the NVIDIA Container Toolkit. The data build in §2 needs only a CPU and internet access, and about 3 GB of disk for the outputs plus the Hugging Face cache.

**Paths.** The commands assume the shared EFS at `/home/ec2-user/SageMaker/efs`, with the repository at `$REPO=/home/ec2-user/SageMaker/efs/Projects/Strands-Decider` and the model at `/home/ec2-user/SageMaker/efs/Models/Qwen3.5-9B`. Change `MOUNT=...` for another root.

### 1.1 Code

**ms-swift is vendored in `ms-swift/`.** It holds upstream modelscope/ms-swift at commit `5c7f3ae` with our changes already applied, so it needs no clone or patching. `patches/ms-swift-letter-readout.patch` records those changes against upstream, for review or for moving to a newer upstream:

```bash
git clone https://github.com/modelscope/ms-swift.git /tmp/ms-swift-new && cd /tmp/ms-swift-new && git apply $REPO/patches/ms-swift-letter-readout.patch
```

decider is not vendored: it holds the data builders and its Jev mapping.

```bash
cd $REPO
[ -d decider ] || git clone https://github.com/Mapika/decider.git decider    # this project used decider-ai 1.10.0
```

### 1.2 Docker images (recommended)

The training image builds on the evaluation image (verl + transformers 5.17).

```bash
docker build -t strands-decider-eval:latest docker/eval
docker build -f docker/train/Dockerfile -t strands-decider-train:latest ms-swift    # rebuild after editing ms-swift
docker run --rm --gpus all strands-decider-train:latest python -c "import swift, transformers, fla; print(swift.__version__, transformers.__version__)"
```

### 1.3 Or a conda environment

This is the environment used for the CPU smoke tests below.

```bash
conda create -y -p $MOUNT/envs/decider python=3.12
PY=$MOUNT/envs/decider/bin/python
$PY -m pip install torch torchvision                     # GPU build; CPU: --index-url https://download.pytorch.org/whl/cpu
$PY -m pip install "transformers==5.17.0" -e ./ms-swift datasets peft accelerate scikit-learn pytest
$PY -m pip install flash-linear-attention               # GPU only: fast Gated DeltaNet kernels for Qwen3.5
```

Without `flash-linear-attention`, transformers prints "`chunk_gated_delta_rule` is falling back to its reference PyTorch implementation". That is correct but much slower. `causal_conv1d` is optional.

---

## 2. Data preparation (CPU)

### 2.1 Build decider's mixture

This takes about 20 minutes on 16 CPUs.

```bash
PY=$MOUNT/envs/decider/bin/python HF_HOME=$MOUNT/hf_cache scripts/build_decider_data.sh data/decider
```

It writes:
- `data/decider/tasks.pkl`: about 0.97M converted examples from about 100 registered tasks.
- `data/decider/mixture_full.pkl`: the full mixture, **1,543,567 examples**. On top of the plain examples it adds wide label sets, padded and described options, JSON states, single-question views, isolated score levels, decider's teacher-written questions, routing, shell commands and 90k rule-based decisions.
- `data/decider/probes.pkl`: decider's evaluation probes.

Two tasks fail on our build, and neither matters for training: `games` needs `gymnasium`, and decider-4b's mixture had no game rows either; `trec_fine` is an evaluation-only probe. `contrastive` is 0 because `teacher_data/contrastive_pairs.jsonl` isn't in decider's repository.

### 2.2 Convert it to ms-swift decision records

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

Conversion rules (`decision_model/swift_records.py`):
- **Kinds:** a no/yes or false/true pair becomes `noul`, reordered false first. Ascending `i: …` levels (decider's scale form) become `score`. Everything else is `choice`.
- **Choice options:** shuffled once per question. Lists over 26 are subsampled, always keeping the gold option and any abstain option.
- **Dropped:** questions without a gold answer, and scales over 26 levels.
- **One row per question.** Each record keeps all its questions, and ms-swift fans them out into one row each.

Prompt lengths with the Qwen3.5 tokenizer (2,000-row sample): median 126 tokens, mean 322, p90 605, p99 about 5,200, max about 9,900. 0.5% exceed 8,192 and are dropped (`--truncation_strategy delete`).

Use `--train_examples N` for a larger pool. 400 steps consume about 77k questions (§3).

### 2.3 Check the data (optional)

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

---

## 3. Training (8 GPUs, LoRA r32)

```bash
scripts/train_swift_decision.sh /home/ec2-user/SageMaker/efs/Models/Qwen3.5-9B output/qwen35_9b_decision_lora32
```

The launcher runs `swift sft` in `strands-decider-train:latest`. ms-swift starts `torchrun` with `NPROC_PER_NODE` = the number of GPUs (DDP). The recipe follows *Releasing the Inner Jev*:

| Setting | Value |
|---|---|
| Model | `--model_type generic_decision --task_type decision` (letter readout, A–Z) |
| Data | `--dataset decider_train --val_dataset decider_val` (plugin `scripts/swift_decider_plugin.py`) |
| Loss | `--loss_type distill_rps`: cross-entropy over each question's options against its target distribution, + 0.5 × RPS on score questions |
| LoRA | rank 32, alpha 64, dropout 0, `--target_modules all-linear`. For Qwen3.5 this means q/k/v/o, gate/up/down and the Gated DeltaNet projections `in_proj_qkv/z/a/b`, `out_proj`; it does **not** include `lm_head`. The 54 letter biases train jointly |
| Batch | 6 questions × 8 GPUs × 4 accumulation = **192 questions per step** (`PER_DEVICE=3` doubles the accumulation for 80 GB GPUs) |
| Steps and schedule | `--max_steps 400`, lr 1e-4, `warmup_stable_decay`: warm-up to step 250, constant to 300, cosine to 0 at 400 |
| Length | `--max_length 8192 --truncation_strategy delete` |
| Precision | bf16 weights, gradient checkpointing |
| Evaluation and saving | validation every 100 steps; checkpoints every 100 steps (`--save_total_limit 5`) |
| Temperatures | ms-swift's `temperature_calibration` callback fits a global and a per-kind temperature on `decider_val` after training (Brier objective, 2-fold cross-validated report) and writes them to `scoring_head.json` |

**Weights & Biases.** The launcher adds `--report_to wandb` when W&B credentials exist (`WANDB_API_KEY`, or an `api.wandb.ai` entry in `~/.netrc`, which is mounted read-only into the container). It logs to project `decider` (`WANDB_PROJECT`), run name = the output folder (`WANDB_NAME`), and the key's default entity unless `WANDB_ENTITY` is set. `WANDB=0` turns it off. For a run started without it, `scripts/wandb_follow.py <run dir> --project decider` streams `logging.jsonl` to W&B afterwards or while training:

```bash
docker run -d --name wandb_follow -v $MOUNT:$MOUNT -v $HOME/.netrc:/root/.netrc:ro -w $REPO strands-decider-train:latest \
  python scripts/wandb_follow.py output/qwen35_9b_decision_lora32/v0-<date> --project decider
```

Any extra argument goes to `swift sft` and overrides the defaults, for example `--max_steps 800`, `--learning_rate 5e-5` or `--lora_rank 64`. `NGPU=4` uses 4 GPUs (the accumulation is recomputed to keep 192 questions per step).

**Outputs** (`output/qwen35_9b_decision_lora32/v0-<date>/`):
- `checkpoint-100` … `checkpoint-400`, each with:
  - `adapter_model.safetensors`, `adapter_config.json` (LoRA);
  - `scoring_head.safetensors` (the letter biases);
  - `scoring_head.json` (letter ids, ranges and the fitted temperatures, in the last checkpoint);
- `logging.jsonl` (loss, accuracy, lr, eval_loss, eval_acc), `args.json`, and `train.log` in the output folder.

The end of the log shows the calibration, for example (format from the CPU smoke test):

```
temperature_calibration: base metrics (pre-training, n=...): accuracy=..., ece=..., brier=..., nll=...
temperature_calibration done (loss=brier, head_T=...): noul: T=... ; choice: T=... ; score: T=...
temperature_calibration: base (pre-training) vs tuned (out-of-fold): accuracy a -> b, ece c -> d, ...
```

**Memory and time** (estimates, not yet measured on GPUs). The bf16 weights take about 18 GB. ms-swift's generic head also keeps full-vocabulary logits (248k columns) and every layer's hidden states for each row. That adds roughly 6 GB per 8k-token row, and most rows are a few hundred tokens. Batches of 6 fit on 80 GB GPUs in the typical case; use `PER_DEVICE=3` if a long-row batch runs out of memory. 400 steps cover about 77k questions and about 25M tokens, so expect well under an hour on 8 H100s.

### CPU smoke test (what was run here, with no GPU host available)

The same flags, scaled down, on Qwen3.5-0.8B:

```bash
DECIDER_SWIFT_DATA=/tmp/swift_smoke USE_HF=1 CUDA_VISIBLE_DEVICES="" swift sft \
  --model $MOUNT/Models/Qwen3.5-0.8B --model_type generic_decision --task_type decision \
  --external_plugins scripts/swift_decider_plugin.py --dataset decider_train#64 --val_dataset decider_val#48 \
  --loss_type distill_rps --tuner_type lora --lora_rank 32 --lora_alpha 64 --target_modules all-linear \
  --torch_dtype float32 --per_device_train_batch_size 4 --gradient_accumulation_steps 2 --max_steps 6 \
  --learning_rate 1e-4 --lr_scheduler_type warmup_stable_decay --warmup_steps 2 \
  --lr_scheduler_kwargs '{"num_decay_steps": 2, "decay_type": "cosine"}' --max_length 1024 \
  --eval_steps 6 --save_steps 6 --output_dir /tmp/swift_smoke/out
```

What it confirmed:
- The data loaded and fanned out to 2,334 question rows; the letter prompts rendered as shown above.
- The learning rate followed warm-up, hold and decay.
- Validation accuracy went from 0.19 to 0.65.
- The temperature fit ran, and `scoring_head.json` was written into the checkpoint.
- `swift infer --metric acc` and the OpenDecisions predictor loaded the checkpoint.

The smoke data came from decider's teacher-written questions, before the full mixture was ready.

---

## 4. Evaluation

### 4.1 Validation and temperatures (during training)

`eval_loss` and `eval_acc` appear in `logging.jsonl` every 100 steps. The temperature-calibration lines at the end give accuracy, ECE, Brier and NLL on `decider_val` before and after training.

### 4.2 decider's held-out tasks

```bash
CK=output/qwen35_9b_decision_lora32/v0-<date>/checkpoint-400
docker run --rm --gpus '"device=0"' -v $MOUNT:$MOUNT -w $REPO -e USE_HF=1 strands-decider-train:latest \
  swift infer --model $MOUNT/Models/Qwen3.5-9B --model_type generic_decision --adapters $CK \
    --external_plugins scripts/swift_decider_plugin.py --val_dataset decider_heldout --metric acc \
    --max_batch_size 4 --result_path $CK/heldout_predictions.jsonl
```

Keep `--max_batch_size` small (4): ms-swift's head builds full-vocabulary logits for every position, and a batch of 32 with one long prompt needed 111 GiB. Each result line has the per-option probabilities (`response: [{"index", "probs"}]`), and the log prints `{'acc': ...}`. For accuracy at the start, run the same command without `--adapters`.

### 4.3 OpenDecisions (the selection metric)

```bash
# trained model (8 GPUs, one shard each)
scripts/eval_opendecisions.sh --model $MOUNT/Models/Qwen3.5-9B --adapters $CK \
    --out outputs/opendecisions/qwen35_9b_swift_lora32 --predictor swift
# the same prompt and readout, zero-shot (no adapter), for comparison
scripts/eval_opendecisions.sh --model $MOUNT/Models/Qwen3.5-9B \
    --out outputs/opendecisions/qwen35_9b_swift_zeroshot --predictor swift
```

`scripts/predict_swift_decision.py` renders each item with decider's Jev mapping:
- choice options: `name: description`;
- noul options: `no: …` / `yes: …`, false first;
- score options: `i: description`.

It then runs ms-swift's `TransformersEngine`: the same template, head, trained biases and fitted temperatures as training. The script writes `predictions.jsonl`, `score.txt` / `score.json` (the official `score.py`: Capability, Intelligence, Calibration, TVD) and `breakdown.txt` (accuracy against confidence per type, family and tier).

Reference points on OpenDecisions (zero-shot, T = 1, from `README.md`): Qwen3.5-9B with the quyet-v1 prompt scores 60.6 and with the semif prompt 59.1. Quyet-1.0-Large scores 81.3, and Jeff-1.0-Large reports 85.1 on the OpenDecisions leaderboard. **OpenDecisions is used for model selection only; never train on it or fit temperatures on it.**

---

### 4.4 Everything in one command

`scripts/run_experiment.sh MODEL NAME [swift sft arguments]` trains with the launcher and then evaluates the trained checkpoint and the zero-shot base model on OpenDecisions and on decider's held-out tasks. It writes a summary to `outputs/experiments/NAME.txt`. For example:

```bash
PER_DEVICE=12 scripts/run_experiment.sh $MOUNT/Models/Qwen3.5-2B qwen35_2b_decision_lora32
PER_DEVICE=4 scripts/run_experiment.sh $MOUNT/Models/gemma-4-31B-it gemma4_31b_decision_lora32 \
    --target_regex "^model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
```

Gemma 4 loads with its vision tower, so restrict LoRA to the language model with `--target_regex`. Otherwise `all-linear` would also adapt vision modules that never run on text. Results of Exp1–3 (Qwen3.5-2B, Qwen3.5-9B, Gemma-4-31B-it) are on the project's Notion experiments page.

## 5. Notes and limits

- **26 options at most** for every kind (A–Z). Wider label sets are subsampled in the training data, and requests with more than 26 options are refused at inference.
- **The prompt is ms-swift's bare decision layout**, not the model's chat template and not the Quyet or decider layouts. A model trained here must be evaluated with `--predictor swift`, which uses the same template.
- **Hard labels.** decider's labels are one-hot, except where its teachers wrote soft labels. To add soft targets (the four annotator-vote sets, teacher distillation), give a question `"gold"` as a full distribution over its options. `distill_rps` already treats targets as distributions.
- **Memory.** The full-vocabulary logits in ms-swift's generic head are the main cost (§3). Computing the LM head only at the last position would save most of it, but that is a change to ms-swift we haven't made.
- **Evaluation needs the GPU images.** The GPU path (Docker images, 8-GPU launch, OpenDecisions sharding) has not been run yet: the GPU host went down before training. Everything else was checked on CPU as described in §3.
