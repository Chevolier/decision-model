"""SageMaker inference server for a trained decision model, on vLLM (GET /ping, POST /invocations on port 8080).

The model directory (SM_MODEL_DIR, default /opt/ml/model) holds either
  - a merged model (config.json, the weights, the tokenizer and scoring_head.json; neuron/merge_lora.py writes one), at
    its top level or in merged/ (without scoring_head.json, a base model is served with the zero-shot readout), or
  - base/ (a Hugging Face snapshot) and adapter/ (a `swift sft` checkpoint), as sagemaker/deploy_endpoint.py lays them
    out; the LoRA is then merged into MERGED_DIR (default /tmp/decision-model) at start-up, which needs disk for one
    copy of the weights.
The checkpoint's template must be `generic_decision_chat` (the default of the training jobs) and its head a letter head.

One vLLM server runs per GPU_PER_REPLICA GPUs (default 1: one full model per GPU, nothing split), on ports 8100, 8101,
...; this front end spreads the questions of a request over them. A decision is one prefill and one output token:
/v1/completions with the prompt as token ids, max_tokens=1 and the top-k log-probabilities, then the letter head
(trained letter biases and fitted temperatures from scoring_head.json) on the host, as neuron/decision_client.py and
the benchmarks in docs/speed.md do. /ping answers 200 once every replica is up.

Request (application/json): one instance, a list of instances, or {"instances": [...]}. An instance is
  - a Jev / OpenDecisions item: {"id", "state": str | object, "question": {"type": "choice" | "noul" | "score",
    "instructions": ..., "labels" / "criteria": ...}}, or
  - a decision record: {"id", "state": str, "questions": [{"kind": "choice" | "noul" | "score", "question": str,
    "options": [str, ...]}]} (several questions give one prediction each).
Response: {"predictions": [{"id", "kind", "keys", "probs", "answer"}]}: `keys` name the options in order (Jev labels,
"false"/"true" for noul, level indices for score, option indices for records), `probs` sum to 1, `answer` is the most
probable key. A malformed request gets HTTP 400 with {"error": ...}.

Environment: GPUS_PER_REPLICA (default 1), MAX_MODEL_LEN (default 8192), GPU_MEMORY_UTILIZATION (default 0.90),
TOP_K (log-probabilities per request, default 64), MAX_INSTANCES (per request, default 256), TEMPERATURES (JSON, e.g.
{"choice": 1.28}: overrides the per-kind temperatures of scoring_head.json), VLLM_ARGS (extra `vllm serve` arguments).
"""
from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]           # /opt/decision-model in the image, the repository otherwise
sys.path[:0] = [str(ROOT), str(ROOT / "neuron")]

import httpx  # noqa: E402
from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import JSONResponse, Response  # noqa: E402

from decision_neuron import LETTERS, LetterHead, decide_from_logprobs, prompt_ids  # noqa: E402
from decision_records.swift_records import jev_item_to_record  # noqa: E402

MODEL_DIR = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
MERGED_DIR = Path(os.environ.get("MERGED_DIR", "/tmp/decision-model"))
GPUS_PER_REPLICA = int(os.environ.get("GPUS_PER_REPLICA", "1"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "8192"))
GPU_MEMORY_UTILIZATION = os.environ.get("GPU_MEMORY_UTILIZATION", "0.90")
TOP_K = int(os.environ.get("TOP_K", "64"))
MAX_INSTANCES = int(os.environ.get("MAX_INSTANCES", "256"))
BASE_PORT = 8100


def log(fmt: str, *args) -> None:
    print(f"[serve] {time.strftime('%H:%M:%S')} " + fmt % args, flush=True)


class BadRequest(ValueError):
    pass


# ------------------------------------------------------------------------------------------------ requests
# Decision records are read as ms-swift's GenericDecisionPreprocessor reads them (ms-swift/swift/dataset/preprocessor/
# decision.py: ScoringPreprocessor and JevPreprocessor), so a record gets the prompt it got in training and evaluation.
KIND_ALIASES = {"noul": "noul", "yes_no": "noul", "yn": "noul", "bool": "noul", "choice": "choice",
                "multiple_choice": "choice", "mcq": "choice", "select": "choice", "score": "score", "rating": "score",
                "ordinal": "score", "likert": "score"}
DEFAULT_OPTIONS = {"noul": ["false", "true"], "score": ["0", "1", "2", "3", "4", "5"]}


def _first(d: dict, keys, default=None):
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    return default


def _state_text(state) -> str:
    if isinstance(state, str):
        return state
    if state is None:
        return ""
    if isinstance(state, dict):
        return "\n".join(v for v in state.values() if isinstance(v, str) and v.strip())
    return str(state)


def _option_text(option) -> str:
    if isinstance(option, str):
        return option
    if isinstance(option, dict):
        return str(option["text"] if option.get("text") is not None else option.get("key", ""))
    raise BadRequest(f"an option must be a string or an object, got {option!r}")


def record_questions(record: dict) -> tuple[str, list[tuple[str, str, list[str]]]]:
    """A decision record -> (state text, [(kind, question, options)])."""
    state = _state_text(_first(record, ("state", "context", "passage", "text"), ""))
    packed = record.get("questions")
    sources = packed if isinstance(packed, list) and packed and isinstance(packed[0], dict) else [record]
    out = []
    for q in sources:
        kind, question = _first(q, ("kind", "type", "question_type")), _first(q, ("question", "prompt", "query"))
        if kind is None or question is None:
            raise BadRequest(f"{record.get('id')}: a question needs a kind and a question text")
        kind = KIND_ALIASES.get(str(kind).strip().lower())
        if kind is None:
            raise BadRequest(f"{record.get('id')}: unknown question kind; expected noul, choice or score")
        options = [_option_text(o) for o in (_first(q, ("options", "opts", "choices")) or [])]
        if not options:
            if kind == "choice":
                raise BadRequest(f"{record.get('id')}: a choice question must provide its options")
            options = list(DEFAULT_OPTIONS[kind])
        out.append((kind, question, options))
    return state, out


def parse_instances(instances: list) -> list[tuple[str, str, list[str], str, str, list[str]]]:
    """Instances -> one (id, kind, keys, state, question, options) per question."""
    rows = []
    for inst in instances:
        if not isinstance(inst, dict):
            raise BadRequest("every instance must be a JSON object")
        iid = inst.get("id", "")
        if isinstance(inst.get("question"), dict):        # a Jev item; a flat record's question is a string
            try:
                record, keys = jev_item_to_record(inst)
            except Exception as e:                     # malformed state / question / criteria
                raise BadRequest(f"{iid}: {type(e).__name__}: {e}") from e
            q = record["questions"][0]
            rows.append((iid, q["kind"], keys, record["state"], q["question"], q["options"]))
        elif "questions" in inst or "question" in inst:
            if "questions" in inst and (not isinstance(inst["questions"], list) or not inst["questions"]):
                raise BadRequest(f"{iid}: 'questions' must be a non-empty list")
            state, qs = record_questions(inst)
            for i, (kind, question, options) in enumerate(qs):
                rows.append((iid if len(qs) == 1 else f"{iid}::q{i}", kind, [str(k) for k in range(len(options))],
                             state, question, options))
        else:
            raise BadRequest(f"{iid}: an instance needs 'question' (Jev item) or 'questions' (record)")
    return rows


# ------------------------------------------------------------------------------------------------ model and replicas
def model_path() -> Path:
    """The merged model to serve: given, or merged at start-up from base/ + adapter/."""
    for d in (MODEL_DIR / "merged", MODEL_DIR):
        if (d / "config.json").exists():
            return d
    base, adapter = MODEL_DIR / "base", MODEL_DIR / "adapter"
    if not ((base / "config.json").exists() and (adapter / "adapter_config.json").exists()):
        sys.exit(f"{MODEL_DIR}: neither a merged model (config.json + scoring_head.json) nor base/ + adapter/")
    args = adapter / "args.json"
    template = json.loads(args.read_text()).get("template") if args.exists() else None
    if template not in (None, "generic_decision_chat"):
        sys.exit(f"{adapter}: template {template!r}; this server renders generic_decision_chat prompts only")
    if not MERGED_DIR.exists():       # SageMaker restarts a failed container with /tmp kept: reuse a finished merge
        import shutil
        from merge_lora import merge
        t = time.time()
        partial = MERGED_DIR.with_name(MERGED_DIR.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        log("merging %s into %s -> %s", adapter, base, MERGED_DIR)
        merge(base, adapter, partial)
        partial.rename(MERGED_DIR)                        # only a complete merge gets the final name
        log("merged in %.0f s", time.time() - t)
    return MERGED_DIR


def gpu_count() -> int:
    out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
    return sum(line.startswith("GPU ") for line in out.splitlines())


def start_replicas(model: Path) -> list[str]:
    n = gpu_count() // GPUS_PER_REPLICA
    if n < 1:
        sys.exit(f"{gpu_count()} GPUs, GPUS_PER_REPLICA={GPUS_PER_REPLICA}")
    config = json.loads((model / "config.json").read_text())
    extra = ["--limit-mm-per-prompt", '{"image": 0, "audio": 0, "video": 0}'] if "vision_config" in config else []
    extra += shlex.split(os.environ.get("VLLM_ARGS", ""))
    urls = []
    for i in range(n):
        gpus = ",".join(str(g) for g in range(i * GPUS_PER_REPLICA, (i + 1) * GPUS_PER_REPLICA))
        cmd = ["vllm", "serve", str(model), "--served-model-name", "decision", "--host", "127.0.0.1",
               "--port", str(BASE_PORT + i), "--dtype", "bfloat16", "--max-model-len", str(MAX_MODEL_LEN),
               "--max-logprobs", str(TOP_K), "--logprobs-mode", "raw_logprobs", "--enable-prefix-caching",
               "--gpu-memory-utilization", GPU_MEMORY_UTILIZATION, "--tensor-parallel-size", str(GPUS_PER_REPLICA),
               *extra]                                  # request logging is off by default in vLLM 0.32
        S.procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpus}))  # nosemgrep -- argument list without a shell; VLLM_ARGS is set by the deployer
        urls.append(f"http://127.0.0.1:{BASE_PORT + i}")
    log("%d vLLM replica(s) of %s, %d GPU(s) each", n, model, GPUS_PER_REPLICA)
    return urls


def dead_replica() -> str | None:
    for i, proc in enumerate(S.procs):
        if proc.poll() is not None:
            return f"vLLM replica {i} exited with code {proc.returncode} (its error is in the log above)"
    return None


class State:
    ready = False
    error: str | None = None
    tokenizer = None
    head: LetterHead | None = None
    urls: list[str] = []
    procs: list[subprocess.Popen] = []
    next_url = None
    http: httpx.AsyncClient | None = None
    loader: asyncio.Task | None = None


S = State()


async def _load() -> None:
    try:
        model = await asyncio.to_thread(model_path)
        from transformers import AutoTokenizer
        S.tokenizer = AutoTokenizer.from_pretrained(str(model))
        head = model / "scoring_head.json"
        S.head = LetterHead.from_json(head) if head.exists() else LetterHead.zero_shot(S.tokenizer)
        if os.environ.get("TEMPERATURES"):
            S.head.temperatures.update({k: float(v) for k, v in json.loads(os.environ["TEMPERATURES"]).items()})
        log("head %s, temperatures %s (head %.3f)", head if head.exists() else "zero-shot", S.head.temperatures,
            S.head.head_temperature)
        S.urls = start_replicas(model)
        S.next_url = itertools.cycle(S.urls)
        # idle connections expire before vLLM (uvicorn) closes them after 5 s, so a request rarely meets a closed one
        S.http = httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=1024, keepalive_expiry=2))
        t = time.time()
        pending = set(S.urls)
        while pending:
            if dead := dead_replica():
                raise RuntimeError(dead)
            for u in list(pending):
                try:
                    if (await S.http.get(u + "/health", timeout=5)).status_code == 200:
                        pending.discard(u)
                except httpx.HTTPError:
                    pass
            await asyncio.sleep(5)
        S.ready = True
        log("ready: %d replica(s) up in %.0f s", len(S.urls), time.time() - t)
    except BaseException as e:                         # noqa: BLE001
        S.error = f"{type(e).__name__}: {e}"
        log("start-up failed: %s", S.error)
        # Exit: the error is then the last thing in the log. SageMaker restarts the container until the start-up health
        # check times out (deploy_endpoint.py --startup-timeout), and only then fails the endpoint.
        os._exit(1)


@contextlib.asynccontextmanager
async def lifespan(_app):
    S.loader = asyncio.get_running_loop().create_task(_load())     # keep a reference: the loop holds tasks weakly
    yield


app = FastAPI(lifespan=lifespan)


async def decide(row) -> dict:
    iid, kind, keys, state, question, options = row
    ids = prompt_ids(S.tokenizer, state, question, options)
    body = {"model": "decision", "prompt": ids, "max_tokens": 1, "temperature": 0.0, "logprobs": TOP_K,
            "return_tokens_as_token_ids": True}
    for attempt in range(3):                           # a decision has no side effects: retry a dropped connection
        try:
            r = await S.http.post(next(S.next_url) + "/v1/completions", json=body)
            break
        except (httpx.ReadError, httpx.RemoteProtocolError, httpx.ConnectError):
            if attempt == 2:
                raise
    if r.status_code == 400:
        raise BadRequest(f"{iid}: {r.json().get('error', {}).get('message', r.text)}")
    r.raise_for_status()
    top = r.json()["choices"][0]["logprobs"]["top_logprobs"][0]
    d = decide_from_logprobs(S.head, kind, len(options), {int(k.split(":", 1)[1]): float(v) for k, v in top.items()})
    return {"id": iid, "kind": kind, "keys": keys, "probs": d.probs,
            "answer": keys[max(range(len(d.probs)), key=d.probs.__getitem__)]}


@app.get("/ping")
def ping():
    if S.ready and (dead := dead_replica()):
        S.error = dead
    if S.error:
        return JSONResponse({"error": S.error}, status_code=500)
    return Response(status_code=200 if S.ready else 503)


@app.post("/invocations")
async def invocations(request: Request):
    if not S.ready:
        return JSONResponse({"error": "the model is still loading"}, status_code=503)
    try:
        body = json.loads(await request.body())
    except json.JSONDecodeError as e:
        return JSONResponse({"error": f"invalid JSON: {e}"}, status_code=400)
    instances = body.get("instances", body) if isinstance(body, dict) else body
    instances = instances if isinstance(instances, list) else [instances]
    if len(instances) > MAX_INSTANCES:
        return JSONResponse({"error": f"at most {MAX_INSTANCES} instances per request"}, status_code=400)
    try:
        rows = parse_instances(instances)
        for iid, kind, _, _, _, options in rows:
            lo, hi = S.head.ranges[kind]
            if not 1 <= len(options) <= min(hi - lo, len(LETTERS)):
                raise BadRequest(f"{iid}: a {kind} question takes 1 to {min(hi - lo, len(LETTERS))} options, "
                                 f"got {len(options)}")
        predictions = await asyncio.gather(*(decide(r) for r in rows))
    except BadRequest as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"predictions": predictions}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("SAGEMAKER_BIND_TO_PORT", "8080")), workers=1)
