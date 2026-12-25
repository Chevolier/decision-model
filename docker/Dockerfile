# The image for training and evaluation: the verl image (CUDA, PyTorch, flash-attention) plus transformers 5.17 (which
# knows Gemma 4), ms-swift with this repository's patch in ./ms-swift (letter readout over A..Z for generic_decision) and
# flash-linear-attention (the fast Gated DeltaNet kernels of Qwen3.5). Fetch ms-swift first, then build from the
# repository root with ms-swift as the build context; rebuild after changing ms-swift (the image holds a copy of it):
#
#   scripts/fetch_ms_swift.sh             # modelscope/ms-swift 5c7f3ae + patches/ms-swift-5c7f3ae.patch -> ./ms-swift
#   docker build -f docker/Dockerfile -t decision-model:latest ms-swift
FROM verlai/verl:vllm018.dev1
COPY . /opt/ms-swift
RUN pip install --no-cache-dir -e /opt/ms-swift \
 && pip install --no-cache-dir "transformers==5.17.0" "qwen_vl_utils>=0.0.14" flash-linear-attention \
 && python -c "import swift, transformers; print('ms-swift', swift.__version__, 'transformers', transformers.__version__)"
# On Hopper GPUs (H100, H200) flash-linear-attention refuses the Gated DeltaNet backward with Triton < 3.7.1, and
# torch 2.10 pins Triton 3.6; with tilelang installed it runs that kernel through tilelang instead.
RUN pip install --no-cache-dir tilelang
