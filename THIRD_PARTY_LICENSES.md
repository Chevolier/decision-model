# Third-party code, dependencies and licenses

This repository's own code is licensed under MIT-0 ([LICENSE](LICENSE)). This file lists the third-party code it
contains, what it downloads or runs on, and their licenses. License names are as stated by each project or package;
check the upstream terms before redistributing anything.

## 1. Third-party code in this repository

| Path | Source | License |
|---|---|---|
| `neuron/gemma4/` | `contrib/models/gemma4` of [vLLM Neuron](https://github.com/vllm-project/vllm-neuron) release 0.32.0.1.3.0; model code by Armin Agha-Ebrahim. Our changes are listed in [`neuron/gemma4/NOTICE`](neuron/gemma4/NOTICE) | Apache-2.0 |
| `decision_records/jev_mapping.py` | [decider](https://github.com/Mapika/decider) 1.10.0, copied unchanged, Copyright 2026 Mark Marosi | Apache-2.0 |
| `patches/ms-swift-5c7f3ae.patch` | our changes to [ms-swift](https://github.com/modelscope/ms-swift) (9 files); a modification of Apache-2.0 code | Apache-2.0 |

The Apache License 2.0 text: [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).

## 2. Downloaded at setup (not included)

| Component | Version | How it is obtained | License |
|---|---|---|---|
| [ms-swift](https://github.com/modelscope/ms-swift) | commit `5c7f3ae2ce4b9a221a773443ff2ee1d1ebb5d552` (4.7.0.dev0, 2026-10-20) | `scripts/fetch_ms_swift.sh` clones it into `ms-swift/` and applies the patch | Apache-2.0 |
| Training base image `verlai/verl:vllm018.dev1` | see [docs/dependencies/training-image.md](docs/dependencies/training-image.md) | `docker/Dockerfile` | verl: Apache-2.0; contents: see below |
| Serving base image `vllm/vllm-openai:v0.32.0` | see [docs/dependencies/serving-image.md](docs/dependencies/serving-image.md) | `sagemaker/Dockerfile.serve` | vLLM: Apache-2.0; contents: see below |
| AWS Neuron DLAMI virtual environment (`aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0`) | Neuron SDK of vLLM Neuron 0.32.0.1.3.0 | preinstalled on the Neuron DLAMI | vLLM Neuron: Apache-2.0; Neuron SDK packages (neuronx-cc, torch-neuronx, NKI, nkilib, ...): their own licenses, see the [AWS Neuron documentation](https://awsdocs-neuron.readthedocs-hosted.com/) |

Both Docker images also contain the **NVIDIA CUDA libraries** (cuBLAS, cuDNN, NCCL, ...; `LicenseRef-NVIDIA-Proprietary`
in the package metadata, governed by NVIDIA's license agreements) and **Ubuntu system packages**, some under GPL or
LGPL (for example `python-apt`, `PyGObject`, `launchpadlib`). They come from the base images; this repository does
not modify or redistribute them. Every installed Python distribution, with its version and license metadata, is
listed in [docs/dependencies/](docs/dependencies/), generated with `scripts/list_licenses.py`; a few packages state
no license in their metadata and are marked "not stated" there.

## 3. Direct Python dependencies

| Package | Used by | Version (training image / serving image) | License |
|---|---|---|---|
| ms-swift | training, evaluation | 4.7.0.dev0 (patched) / – | Apache-2.0 |
| torch | training, merge, benchmarks | 2.10.0 / 2.13.0 | BSD-3-Clause (2.13: Apache-2.0 AND BSD-3-Clause AND MIT AND others, per its metadata) |
| transformers | training, tokenizers | 5.17.0 / 5.19.0 | Apache-2.0 |
| peft | LoRA training | 0.18.1 / – | Apache-2.0 |
| accelerate, datasets | training | 1.13.0, 4.8.4 / – | Apache-2.0 |
| safetensors | LoRA merge | 0.8.0 / 0.8.0 | Apache-2.0 |
| flash-linear-attention | Qwen3.5 training | 0.6.1 / – | MIT |
| tilelang | Qwen3.5 training on Hopper | 0.1.16 / – | MIT |
| qwen-vl-utils | Qwen3.5 processor | 0.0.14 / – | Apache-2.0 |
| wandb | optional logging | 0.25.1 / – | MIT |
| vllm | serving, GPU benchmarks | – / 0.32.0 | Apache-2.0 |
| fastapi, uvicorn | SageMaker serving front end | – / 0.136.3, 0.54.0 | MIT, BSD-3-Clause |
| httpx | serving front end, benchmark clients | 0.28.1 / 0.28.1 | BSD-3-Clause |
| boto3, botocore | SageMaker scripts (on the host) | host: 1.44.22 | Apache-2.0 |
| matplotlib | figures (`scripts/plot_stress.py`) | host: 3.10.6 | Matplotlib License (PSF-based) |
| pyarrow | evaluation-set sampling | host: 21.0.0 | Apache-2.0 |
| pytest | tests | host: 8.4.2 | MIT |

## 4. Models (downloaded by the user, not included)

| Model | License |
|---|---|
| [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | Apache-2.0 ([Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license)) |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), Qwen3.5-4B, Qwen3.5-9B | Apache-2.0 |

Fine-tuned checkpoints are derivatives of these base models and follow their licenses.

## 5. Datasets (downloaded by `scripts/fetch_jeff_data.sh`, not included)

License as stated on each dataset card or repository on 22 December 2026. Some are non-commercial or mixed; check
each source before use.

| Dataset | Used for | License |
|---|---|---|
| [jgeuter/DecisionBank](https://huggingface.co/datasets/jgeuter/DecisionBank) | training | other (mixed; per-row `source_license`) |
| [jgeuter/OpenDecisions](https://huggingface.co/datasets/jgeuter/OpenDecisions) | evaluation | CC-BY-SA-4.0 |
| [JevBench](https://github.com/fstandhartinger/jevbench) public items | evaluation | MIT |
| [startlux-models/DecisionPivot](https://huggingface.co/datasets/startlux-models/DecisionPivot) | evaluation only | core track CC-BY-4.0; reference tasks under their source licenses |
| [SemIf-OpenJev](https://github.com/TheoLeeCJ/SemIf-OpenJev) benchmark files | evaluation | MIT |
| [SetFit/TREC-QC](https://huggingface.co/datasets/SetFit/TREC-QC) | evaluation | not stated on the card |
| [aps/super_glue](https://huggingface.co/datasets/aps/super_glue) (CB) | evaluation | other |
| [alisawuffles/WANLI](https://huggingface.co/datasets/alisawuffles/WANLI) | evaluation | CC-BY-4.0 |
| [google/boolq](https://huggingface.co/datasets/google/boolq) | evaluation | CC-BY-SA-3.0 |
| [cais/mmlu](https://huggingface.co/datasets/cais/mmlu), [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | evaluation | MIT |
| [allenai/ai2_arc](https://huggingface.co/datasets/allenai/ai2_arc) | evaluation | CC-BY-SA-4.0 |
| [allenai/winogrande](https://huggingface.co/datasets/allenai/winogrande) | evaluation | not stated on the card |
| [allenai/sciq](https://huggingface.co/datasets/allenai/sciq) | evaluation | CC-BY-NC-3.0 (non-commercial) |
