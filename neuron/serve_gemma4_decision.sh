#!/usr/bin/env bash
# Serve Gemma-4-31B-it as a decision model on one trn2.3xlarge (one Trainium2 chip, TP=4 at LNC=2), with vLLM Neuron.
#
#   neuron/serve_gemma4_decision.sh /path/to/gemma-4-31B-it            # base model (zero-shot readout)
#   neuron/serve_gemma4_decision.sh /path/to/merged-model              # a trained model with its LoRA merged in
#
# The decision readout needs the next-token log-probabilities at the end of the prompt (max_tokens=1), so the
# server gathers logits (neuron_config.max_logprobs) and allows up to MAX_LOGPROBS top log-probabilities per request.
# Environment overrides: PORT (8000), MAX_MODEL_LEN (4096), MAX_NUM_SEQS (4), PREFILL_BUCKETS (128,256,512,1024,2048: the compiled prefill
# sizes, comma-separated and ascending; a prefill chunk is padded to the smallest that fits and the largest is the prefill
# segment; 512 alone compiles faster), MAX_LOGPROBS (64), GPU_MEM_UTIL (0.70), VENV (the vLLM Neuron venv in /opt).
# Requires the Gemma 4 plugin: sudo $VENV/bin/pip install --no-deps -e neuron/gemma4
set -euo pipefail

MODEL=${1:?usage: $0 /path/to/gemma-4-31B-it}
VENV=${VENV:-/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0}
PORT=${PORT:-8000}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-4}
PREFILL_BUCKETS=${PREFILL_BUCKETS:-128,256,512,1024,2048}
PREFILL_TOKENS=${PREFILL_BUCKETS##*,}   # the largest bucket
MAX_LOGPROBS=${MAX_LOGPROBS:-64}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.70}

export NEURON_LOGICAL_NC_CONFIG=2      # trn2.3xlarge: 4 logical NeuronCores of 24 GB each
export NEURON_SKIP_EFA_AFFINITY=1      # no EFA on trn2.3xlarge
export PATH="$VENV/bin:$PATH"

SEQ_BUCKETS="[1]"
(( MAX_NUM_SEQS > 1 )) && SEQ_BUCKETS="[1, $MAX_NUM_SEQS]"

exec "$VENV/bin/vllm" serve "$MODEL" \
    --served-model-name decision \
    --port "$PORT" \
    --tensor-parallel-size 4 \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens "$PREFILL_TOKENS" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-logprobs "$MAX_LOGPROBS" \
    --logprobs-mode raw_logprobs \
    --enable-prefix-caching \
    --no-async-scheduling \
    --additional-config "{
        \"neuron_config\": {
            \"num_batched_tokens_buckets\": [$PREFILL_BUCKETS],
            \"num_seqs_buckets\": $SEQ_BUCKETS,
            \"max_logprobs\": $MAX_LOGPROBS,
            \"on_device_sampling_config\": {\"all_greedy\": true}
        }
    }"
