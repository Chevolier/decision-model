"""SageMaker inference server for a trained decision model (GET /ping, POST /invocations on port 8080).

The model directory (SM_MODEL_DIR, default /opt/ml/model) holds
  base/      the base model (a Hugging Face snapshot, e.g. Qwen3.5-2B)
  adapter/   a training checkpoint: adapter_model.safetensors, adapter_config.json, scoring_head.{json,safetensors},
             args.json (the prompt template is read from it, the head type from scoring_head.json)
as laid out by sagemaker/deploy_endpoint.py. Probabilities are computed exactly as scripts/predict_decision_sets.py
does (trained letter biases and the checkpoint's fitted temperatures, one forward pass per question).

Request (application/json): one instance, a list of instances, or {"instances": [...]}. An instance is
  - a Jev / OpenDecisions item: {"id", "state": str | object, "question": {"type": "choice" | "noul" | "score",
    "instructions": ..., "labels" / "criteria": ...}}, or
  - a decision record: {"id", "state": str, "questions": [{"kind": "choice" | "noul" | "score", "question": str,
    "options": [str, ...]}]} (several questions give one prediction each).
Response: {"predictions": [{"id", "kind", "keys", "probs", "answer"}]}: `keys` name the options in order (Jev labels,
"false"/"true" for noul, level indices for score, option indices for records), `probs` sum to 1, `answer` is the most
probable key. Environment: MAX_BATCH_SIZE (default 16), MAX_INSTANCES (per request, default 256).
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]           # /opt/decision-model in the image, the repository otherwise
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "decider")]

MODEL_DIR = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
BASE = Path(os.environ.get("BASE_MODEL_DIR", MODEL_DIR / "base"))
ADAPTER = Path(os.environ.get("ADAPTER_DIR", MODEL_DIR / "adapter"))
MAX_BATCH = int(os.environ.get("MAX_BATCH_SIZE", "16"))
MAX_INSTANCES = int(os.environ.get("MAX_INSTANCES", "256"))



def log(fmt: str, *args) -> None:                       # print: ms-swift reconfigures logging when imported
    print(f"[serve] {time.strftime('%H:%M:%S')} " + fmt % args, flush=True)


def _adapter_settings() -> tuple[str, str | None]:
    head = json.loads((ADAPTER / "scoring_head.json").read_text()).get("head_type", "letter")
    args = ADAPTER / "args.json"
    template = json.loads(args.read_text()).get("template") if args.exists() else None
    return head, os.environ.get("TEMPLATE", template)


HEAD, TEMPLATE = _adapter_settings()
os.environ["SWIFT_DECISION_HEAD"] = HEAD                # read by ms-swift when the model is built
os.environ.setdefault("USE_HF", "1")

import torch  # noqa: E402
from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import JSONResponse, Response  # noqa: E402
from swift.dataset.preprocessor.decision import GenericDecisionPreprocessor  # noqa: E402
from swift.infer_engine import RequestConfig, TransformersEngine  # noqa: E402

from predict_decision_sets import infer_wide, to_record  # noqa: E402

log("loading %s + %s (head %s, template %s)", BASE, ADAPTER, HEAD, TEMPLATE)
t0 = time.time()
ENGINE = TransformersEngine(str(BASE), model_type="generic_decision", task_type="decision", adapters=[str(ADAPTER)],
                            torch_dtype=torch.bfloat16, max_batch_size=MAX_BATCH, template_type=TEMPLATE)
PRE = GenericDecisionPreprocessor()
MAX_OPTIONS = 16 if HEAD == "letter16" else None
LOCK = threading.Lock()                                  # one forward pass at a time on the GPU
log("model ready in %.0f s", time.time() - t0)

app = FastAPI()


class BadRequest(ValueError):
    pass


def _split(instance: dict) -> list[dict]:
    """One instance -> single-question records/items (a record with n questions gives n)."""
    if not isinstance(instance, dict):
        raise BadRequest("every instance must be a JSON object")
    if "questions" in instance:
        qs = instance["questions"]
        if not isinstance(qs, list) or not qs:
            raise BadRequest(f"{instance.get('id')}: 'questions' must be a non-empty list")
        return [{**instance, "questions": [q], "id": instance.get("id", "") if len(qs) == 1 else f"{instance.get('id', '')}::q{i}"}
                for i, q in enumerate(qs)]
    if "question" in instance:
        return [instance]
    raise BadRequest(f"{instance.get('id')}: an instance needs 'question' (Jev item) or 'questions' (record)")


def predict(instances: list[dict]) -> list[dict]:
    rows = [r for inst in instances for r in _split(inst)]
    inputs, meta = [], []
    for row in rows:
        try:
            record, keys = to_record(row)
            (inp, ) = PRE.preprocess(record)
        except Exception as e:                           # malformed state/question/options
            raise BadRequest(f"{row.get('id')}: {type(e).__name__}: {e}") from e
        if not MAX_OPTIONS and len(inp["options"][0]) > 26:
            raise BadRequest(f"{row.get('id')}: at most 26 options")
        inp.pop("target_probs", None)
        inputs.append(inp)
        meta.append((row.get("id", ""), record["questions"][0]["kind"], keys))
    with LOCK:
        all_probs = infer_wide(ENGINE, RequestConfig(), inputs, MAX_OPTIONS)
    return [{"id": i, "kind": kind, "keys": keys, "probs": probs, "answer": keys[max(range(len(probs)), key=probs.__getitem__)]}
            for (i, kind, keys), probs in zip(meta, all_probs)]


def _warm_up() -> None:
    """The first forward passes compile kernels (about 30 s); do them before /ping is answered."""
    t = time.time()
    for n in (1, MAX_BATCH):
        predict([{"id": "warmup", "state": "warm-up " * 64,
                  "questions": [{"kind": "choice", "question": "Which?", "options": ["a", "b", "c"]}]}] * n)
    log("warmed up in %.0f s", time.time() - t)


_warm_up()


@app.get("/ping")
def ping():
    return Response(status_code=200)


@app.post("/invocations")
async def invocations(request: Request):
    try:
        body = json.loads(await request.body())
    except json.JSONDecodeError as e:
        return JSONResponse({"error": f"invalid JSON: {e}"}, status_code=400)
    instances = body.get("instances", body) if isinstance(body, dict) else body
    instances = instances if isinstance(instances, list) else [instances]
    if len(instances) > MAX_INSTANCES:
        return JSONResponse({"error": f"at most {MAX_INSTANCES} instances per request"}, status_code=400)
    try:
        import anyio
        predictions = await anyio.to_thread.run_sync(predict, instances)
    except BadRequest as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"predictions": predictions}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("SAGEMAKER_BIND_TO_PORT", "8080")), workers=1)
