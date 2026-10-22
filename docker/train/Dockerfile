# Training image for ms-swift decision models: the evaluation image (verl, transformers 5.17, quyet) plus the vendored,
# modified ms-swift in ./ms-swift (letter readout over A..Z for generic_decision) and flash-linear-attention, the fast Gated
# DeltaNet kernels of Qwen3.5. Build it from the repository root, with ms-swift as the build context:
#
#   docker build -f docker/train/Dockerfile -t strands-decider-train:latest ms-swift
#
# Rebuild after changing ms-swift (the image holds a copy of it).
FROM strands-decider-eval:latest
COPY . /opt/ms-swift
RUN pip install --no-cache-dir -e /opt/ms-swift \
 && pip install --no-cache-dir "transformers==5.17.0" "qwen_vl_utils>=0.0.14" flash-linear-attention \
 && python -c "import swift, transformers; print('ms-swift', swift.__version__, 'transformers', transformers.__version__)"
