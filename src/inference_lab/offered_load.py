"""Bounded fixed-rate arrivals for the streaming completions client."""
from __future__ import annotations

import argparse
import http.client
import json
import math
import platform
import random
import tempfile
import time
import uuid
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from . import benchmark
from .client import request_completion
from .metrics import RequestResult, distribution_ms, summarize

DEFAULTS = {key: value for key, value in benchmark.DEFAULTS.items() if key != "concurrency"}
DEFAULTS.update(max_inflight=4, rate_rps=2.0, warmup_requests=0, timeout_s=30.0)


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("configuration must be a JSON object")
    if set(config) != set(DEFAULTS):
        missing, unknown = set(DEFAULTS) - set(config), set(config) - set(DEFAULTS)
        raise ValueError(f"configuration fields differ: missing={sorted(missing)}, unknown={sorted(unknown)}")
    cap, rate = config["max_inflight"], config["rate_rps"]
    if type(cap) is not int or not 1 <= cap <= 32:
        raise ValueError("max_inflight must be an integer from 1 to 32")
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 < rate <= 100 or not math.isfinite(rate):
        raise ValueError("rate_rps must be finite, positive and at most 100")
    translated = {key: value for key, value in config.items() if key not in ("max_inflight", "rate_rps")}
    translated["concurrency"] = min(cap, config["num_requests"]) if type(config["num_requests"]) is int else cap
    try:
        benchmark.validate_config(translated)
    except OverflowError as exc:
        raise ValueError("configuration numeric value is too large") from exc
    if config["num_requests"] > 1000 or config["num_requests"] / rate > 60:
        raise ValueError("at most 1000 arrivals and a 60-second scheduling window are allowed")
    if config["timeout_s"] > 30 or config["warmup_requests"] > 32:
        raise ValueError("timeout_s must not exceed 30 and warmup_requests must not exceed 32")
    base_url = config["base_url"]
    if any(character.isspace() or ord(character) < 32 for character in base_url):
        raise ValueError("base_url cannot contain whitespace or control characters")
    url = urlsplit(base_url)
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.password is not None or url.query or url.fragment or url.path.rstrip("/") not in ("", "/v1")
            or (url.port is not None and url.port < 1)):
        raise ValueError("base_url must be an http(s) origin, optionally ending in /v1")


def build_plan(config):
    validate_config(config)
    return {"schema_kind": "offered_load_plan", "config": dict(config),
            "scheduled": config["num_requests"],
            "window_s": config["num_requests"] / config["rate_rps"],
            "scheduled_offsets_s": [i / config["rate_rps"] for i in range(config["num_requests"])]}


def run_offered_load(config, environment=None, request_fn=None, clock=None, sleep=None,
                     executor_factory=None, prompt_formatter=None, health_check=None):
    validate_config(config)
    if environment is not None and not isinstance(environment, dict):
        raise ValueError("environment must be a JSON object")
    if config["backend"] == "llama_cpp":
        benchmark.validate_local_environment(environment)
    for name, callback in (("request_fn", request_fn), ("clock", clock), ("sleep", sleep),
                           ("executor_factory", executor_factory), ("prompt_formatter", prompt_formatter),
                           ("health_check", health_check)):
        if callback is not None and not callable(callback):
            raise ValueError(f"{name} must be callable")
    send = request_fn or request_completion
    clock, sleep = clock or time.perf_counter, sleep or time.sleep
    executor_factory = executor_factory or ThreadPoolExecutor
    rows, digest = benchmark.load_workload(config["workload"])
    rng = random.Random(config["seed"])
    prompts = [rng.choice(rows)["prompt"] + f"\nRequest tag: {rng.getrandbits(64):016x}"
               for _ in range(config["num_requests"])]
    warmups = [rows[i % len(rows)]["prompt"] + f"\nWarmup tag: {i}"
               for i in range(config["warmup_requests"])]
    if prompt_formatter is not None:
        prompts = [prompt_formatter(prompt) for prompt in prompts]
        warmups = [prompt_formatter(prompt) for prompt in warmups]
    if any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts + warmups):
        raise ValueError("formatted prompts must be nonempty text")
    (health_check or benchmark.check_backend)(config["base_url"], config["backend"], config["timeout_s"])
    options = {"cache_prompt": False} if config["backend"] == "llama_cpp" else {}

    def call(request_id, prompt):
        return send(config["base_url"], config["model"], prompt, config["max_tokens"],
                    config["timeout_s"], request_id, config["ignore_eos"], **options)

    for i, prompt in enumerate(warmups):
        result = call(-i - 1, prompt)
        if not isinstance(result, RequestResult) or result.request_id != -i - 1 or not result.success:
            raise ValueError("warmup failed")
    arrivals, pending, results = [], {}, []
    rate, count = config["rate_rps"], config["num_requests"]
    window = count / rate

    def record(request_id, decision, outcome):
        planned = request_id / rate
        row = {"request_id": request_id, "scheduled_offset_s": planned,
               "decision_offset_s": decision, "decision_lateness_s": max(0.0, decision - planned),
               "outcome": outcome, "worker_started_offset_s": None, "completed_offset_s": None,
               "lateness_s": None, "arrival_ttft_s": None, "arrival_e2e_s": None, "result": None}
        arrivals.append(row)
        return row

    def worker(request_id):
        started = clock() - origin
        try:
            result = call(request_id, prompts[request_id])
            if not isinstance(result, RequestResult) or result.request_id != request_id:
                raise ValueError("request_fn must return RequestResult with the assigned request_id")
        except Exception as exc:
            result = RequestResult(request_id=request_id, error=f"{type(exc).__name__}: {exc}",
                                   e2e_s=max(0.0, clock() - origin - started))
        return result, started, clock() - origin

    def reap():
        for future, row in list(pending.items()):
            if not future.done():
                continue
            result, started, completed = future.result()
            late = max(0.0, started - row["scheduled_offset_s"])
            row.update(outcome="successful" if result.success else "failed",
                       worker_started_offset_s=started, completed_offset_s=completed, lateness_s=late,
                       arrival_ttft_s=None if result.ttft_s is None else late + result.ttft_s,
                       arrival_e2e_s=late + result.e2e_s, result=asdict(result))
            results.append(result)
            del pending[future]

    with executor_factory(max_workers=config["max_inflight"]) as pool:
        origin = clock()
        deadlines = [origin + i / rate for i in range(count)]
        window_end = origin + window
        index = 0
        while index < count:
            current = clock()
            if current < deadlines[index]:
                sleep(deadlines[index] - current)
                continue
            reap()
            current = clock()
            now = current - origin
            # A late scheduler skips expired slots instead of sending a catch-up burst.
            newest = count if current >= window_end else bisect_right(deadlines, current) - 1
            while index < min(newest, count):
                record(index, now, "scheduler_missed")
                index += 1
            if index == count:
                break
            if len(pending) >= config["max_inflight"]:
                record(index, now, "client_inflight_rejected")
            else:
                row = record(index, now, "admitted")
                pending[pool.submit(worker, index)] = row
            index += 1
        remaining = window_end - clock()
        if remaining > 0:
            sleep(remaining)
        while pending:
            reap()
            if pending:
                sleep(0.01)
        elapsed = max(window, clock() - origin)
    results.sort(key=lambda result: result.request_id)
    successful = sum(row["outcome"] == "successful" for row in arrivals)
    failed = sum(row["outcome"] == "failed" for row in arrivals)
    missed = sum(row["outcome"] == "scheduler_missed" for row in arrivals)
    rejected = sum(row["outcome"] == "client_inflight_rejected" for row in arrivals)
    return {
        "schema_version": 1, "schema_kind": "offered_load", "run_id": str(uuid.uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "synthetic": config["backend"] == "mock", "backend": config["backend"],
        "label": config["label"], "model": config["model"],
        "config": {**config, "workload_sha256": digest},
        "environment": {"python": platform.python_version(), "client_os": platform.system(),
                        "client_machine": platform.machine(), **(environment or {})},
        "arrival_summary": {
            "scheduled": count, "admitted": len(results), "successful": successful, "failed": failed,
            "scheduler_missed": missed, "client_inflight_rejected": rejected,
            "window_s": window, "drain_s": max(0.0, elapsed - window),
            "offered_requests_per_second": count / window,
            "admitted_requests_per_second": len(results) / window,
            "arrival_ttft_ms": distribution_ms(row["arrival_ttft_s"] for row in arrivals if row["outcome"] == "successful"),
            "arrival_e2e_ms": distribution_ms(row["arrival_e2e_s"] for row in arrivals if row["outcome"] == "successful"),
        },
        "admitted_summary": summarize(results, elapsed, config["ttft_slo_ms"], config["e2e_slo_ms"]),
        "arrivals": arrivals,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/offered-load.json"))
    parser.add_argument("--output", type=Path, default=Path("results/offered-load.json"))
    parser.add_argument("--environment", type=Path)
    parser.add_argument("--plan", action="store_true", help="validate and print arrival schedule without contacting a server")
    args = parser.parse_args(argv)
    try:
        supplied = json.loads(args.config.read_text())
        if not isinstance(supplied, dict):
            raise ValueError("configuration file must contain a JSON object")
        config = {**DEFAULTS, **supplied}
        plan = build_plan(config)
        if args.plan:
            print(json.dumps(plan, indent=2, allow_nan=False))
            return 0
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("output already exists; choose a fresh output path")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=args.output.parent):
            pass
        environment = json.loads(args.environment.read_text()) if args.environment else None
        result = run_offered_load(config, environment)
        with args.output.open("x") as handle:
            handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"output": str(args.output), **result["arrival_summary"]}, indent=2))
        summary = result["arrival_summary"]
        return 1 if summary["failed"] + summary["scheduler_missed"] + summary["client_inflight_rejected"] else 0
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError, http.client.HTTPException) as exc:
        parser.exit(2, f"offered-load: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
