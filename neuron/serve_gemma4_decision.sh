#!/usr/bin/env bash
# Serve Gemma-4-31B-it as a decision model on Trainium2 with vLLM Neuron: one chip (trn2.3xlarge, TP=4 at LNC=2) by
# default, or one server over two chips of a larger instance (NEURON_VISIBLE_DEVICES=0-7 TP=8).
#
#   neuron/serve_gemma4_decision.sh /path/to/gemma-4-31B-it            # base model (zero-shot readout)
#   neuron/serve_gemma4_decision.sh /path/to/merged-model              # a trained model with its LoRA merged in
#
# The decision readout needs the next-token log-probabilities at the end of the prompt (max_tokens=1), so the
# server gathers logits (neuron_config.max_logprobs) and allows up to MAX_LOGPROBS top log-probabilities per request.
# PACK (8): one prefill step carries up to PACK whole new prompts (gemma4/src/packing.py; vLLM Neuron runs one per
# step). That needs single-shot prefill without cached tokens, so PACK > 1 turns prefix caching and chunked prefill off,
# compiles prefill buckets up to MAX_MODEL_LEN and raises MAX_NUM_SEQS to at least PACK. PACK_TOKENS (2048): stop adding
# prompts to a step past this many tokens. PACKED_ATTN (nki): attention of a packed step, the nkilib flash attention
# kernel ("nki") or the float32 torch version ("torch"). PACK=1 is vLLM Neuron's one prefill per step, with prefix
# caching and chunked prefill.
# Other overrides: PORT (8000), MAX_MODEL_LEN (4096), MAX_NUM_SEQS (4), PREFILL_BUCKETS (the compiled prefill sizes,
# comma-separated and ascending; a step is padded to the smallest that fits and the largest is the step size; with
# packing 256,512,768,1024,1280,1536,1792,2048,3072,MAX_MODEL_LEN, without 128,256,384,512,768,1024,2048), MAX_LOGPROBS
# (64), GPU_MEM_UTIL (0.90 with packing, else 0.70; packed steps need KV cache for all their prompts), LNC (2) and
# TP (8 / LNC), EXTRA_ARGS (more vllm serve arguments), VENV (the vLLM Neuron venv in /opt). PROFILE_DIR: mount
# /start_profile and /stop_profile and write rank 0's device profiles (.ntff) there.
# Requires the Gemma 4 plugin: sudo $VENV/bin/pip install --no-deps -e neuron/gemma4
set -euo pipefail

MODEL=${1:?usage: $0 /path/to/gemma-4-31B-it}
VENV=${VENV:-/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0}
PORT=${PORT:-8000}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-4}
PACK=${PACK:-8}
if (( PACK > 1 )); then
    PREFILL_BUCKETS=${PREFILL_BUCKETS:-256,512,768,1024,1280,1536,1792,2048,3072,$MAX_MODEL_LEN}
    (( MAX_NUM_SEQS < PACK )) && MAX_NUM_SEQS=$PACK
    CACHE_ARGS="--no-enable-prefix-caching --no-enable-chunked-prefill"
    export GEMMA4_PACK_PREFILLS=$PACK GEMMA4_PACK_TOKENS=${PACK_TOKENS:-2048}
    export GEMMA4_PACKED_ATTN=${PACKED_ATTN:-nki}   # nkilib flash attention; "torch" is the float32 reference
    GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
else
    PREFILL_BUCKETS=${PREFILL_BUCKETS:-128,256,384,512,768,1024,2048}
    CACHE_ARGS="--enable-prefix-caching"
fi
PREFILL_TOKENS=${PREFILL_BUCKETS##*,}   # the largest bucket
MAX_LOGPROBS=${MAX_LOGPROBS:-64}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.70}
LNC=${LNC:-2}                          # logical NeuronCore config: 2 = 4 logical cores, 1 = 8 physical cores
TP=${TP:-$(( 8 / LNC ))}               # every core of the chip

export NEURON_LOGICAL_NC_CONFIG=$LNC   # trn2.3xlarge: 4 logical NeuronCores of 24 GB (LNC=2) or 8 of 12 GB (LNC=1)
export NEURON_SKIP_EFA_AFFINITY=1      # no EFA on trn2.3xlarge
export PATH="$VENV/bin:$PATH"

PROFILER_ARGS=() NEURON_PROFILER=""
if [[ -n ${PROFILE_DIR:-} ]]; then
    PROFILER_ARGS=(--profiler-config '{"profiler": "cuda"}')
    NEURON_PROFILER=", \"neuron_profiler\": {\"activities\": [\"device_profile\"], \"output_dir\": \"$PROFILE_DIR\"}"
fi

SEQ_BUCKETS="[1]"
(( MAX_NUM_SEQS > 1 )) && SEQ_BUCKETS="[1, $MAX_NUM_SEQS]"

exec "$VENV/bin/vllm" serve "$MODEL" \
    --served-model-name decision \
    --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens "$PREFILL_TOKENS" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-logprobs "$MAX_LOGPROBS" \
    --logprobs-mode raw_logprobs \
    $CACHE_ARGS \
    --no-async-scheduling \
    ${EXTRA_ARGS:-} \
    "${PROFILER_ARGS[@]}" \
    --additional-config "{
        \"neuron_config\": {
            \"num_batched_tokens_buckets\": [$PREFILL_BUCKETS],
            \"num_seqs_buckets\": $SEQ_BUCKETS,
            \"max_logprobs\": $MAX_LOGPROBS,
            \"on_device_sampling_config\": {\"all_greedy\": true}
        }$NEURON_PROFILER
    }"
