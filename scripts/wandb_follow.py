"""Stream an ms-swift run's logging.jsonl to Weights & Biases, while it trains or afterwards.

    python scripts/wandb_follow.py output/qwen35_9b_decision_lora32/v0-20261021-122459 --project decider

For a run that was started without `--report_to wandb`. It logs args.json as the run config, then follows
logging.jsonl: every line becomes one wandb.log call at its global step, with evaluation lines (eval_*) under eval/
and the rest under train/. Values that are not numbers (times, the step string) are skipped. The W&B run id is kept
in <run dir>/wandb_follow.json with the number of lines already sent, so a restarted follower resumes the same run.
It stops after the trainer's final summary line (train_runtime) or when the file has not grown for --idle seconds.
Credentials come from the usual places (~/.netrc or WANDB_API_KEY).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path


def numeric(record: dict) -> dict:
    out = {}
    for key, value in record.items():
        try:
            out[key] = float(value)
        except (TypeError, ValueError):
            continue
    return out


def main() -> None:
    import wandb

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="the ms-swift run folder holding logging.jsonl and args.json")
    ap.add_argument("--project", default="decider")
    ap.add_argument("--entity", default=None)
    ap.add_argument("--name", default=None, help="default: the output folder's name")
    ap.add_argument("--poll", type=float, default=15.0)
    ap.add_argument("--idle", type=float, default=3 * 3600.0)
    a = ap.parse_args()

    run_dir = Path(a.run_dir).resolve()
    log_file, state_file = run_dir / "logging.jsonl", run_dir / "wandb_follow.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    args_file = run_dir / "args.json"
    config = json.loads(args_file.read_text()) if args_file.exists() else {}
    run = wandb.init(project=a.project, entity=a.entity, name=a.name or run_dir.parent.name, config=config,
                     id=state.get("id"), resume="allow", job_type="train")
    state["id"] = run.id
    sent = int(state.get("lines", 0))
    print(f"following {log_file} -> {run.url} (from line {sent})", flush=True)

    last_growth, finished = time.time(), False
    while not finished:
        lines = log_file.read_text().splitlines() if log_file.exists() else []
        for line in lines[sent:]:
            sent += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            m = re.match(r"(\d+)/(\d+)", str(record.get("global_step/max_steps", "")))
            values = numeric(record)
            if "train_runtime" in record:
                run.summary.update({f"final/{k}": v for k, v in values.items()})
                finished = True
                continue
            prefix = "eval/" if any(k.startswith("eval_") for k in record) else "train/"
            payload = {prefix + k.removeprefix("eval_"): v for k, v in values.items()}
            if m:
                run.log(payload, step=int(m.group(1)))
            last_growth = time.time()
        state["lines"] = sent
        state_file.write_text(json.dumps(state))
        if time.time() - last_growth > a.idle:
            print("no new lines; stopping", flush=True)
            break
        if not finished:
            time.sleep(a.poll)
    run.finish()
    print(f"done: {sent} lines sent to {run.url}", flush=True)


if __name__ == "__main__":
    main()
