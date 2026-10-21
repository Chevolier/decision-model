# Evaluation image: the verl image plus a transformers that knows Gemma 4 (model type `gemma4`).
# verlai/verl:vllm018.dev1 ships transformers 5.3.0, which predates Gemma 4; Jeff-1.0 was built with 5.17.0.
#
#   docker build -t strands-decider-eval:latest docker/eval
FROM verlai/verl:vllm018.dev1
RUN pip install --no-cache-dir "transformers==5.17.0" "quyet==1.0.2"
