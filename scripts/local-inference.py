#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PROFILES = ("f16-serial", "f16-batched", "q4-batched")
ALIAS = "inference-model"
CONTEXT = 2048


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def stop_owned(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def clean_environment():
    # Existing llama.cpp settings must not change the locked experiment.
    return {key: value for key, value in os.environ.items()
            if not key.startswith(("LLAMA_", "GGML_", "INFERENCE_API_KEY"))}


def run_bounded(argv, logpath, budget_s, env=None):
    logpath = Path(logpath)
    save_json(logpath.with_suffix(".command.json"), {"argv": [str(x) for x in argv],
                                                   "budget_s": budget_s})
    print(f"{logpath.name}: starting (limit {budget_s}s)", flush=True)
    started = time.monotonic()
    with logpath.open("wb") as log:
        process = subprocess.Popen([str(x) for x in argv], stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, env=env or clean_environment())
        try:
            while True:
                remaining = budget_s - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError(f"{logpath.name} exceeded {budget_s}s")
                try:
                    code = process.wait(timeout=min(15, remaining))
                    break
                except subprocess.TimeoutExpired:
                    tail = logpath.read_text(errors="replace").splitlines()[-1:]
                    print(f"{logpath.name}: {int(time.monotonic() - started)}s; "
                          f"{tail[0][-180:] if tail else 'working'}", flush=True)
            if code:
                tail = logpath.read_text(errors="replace").splitlines()[-8:]
                raise RuntimeError(f"{logpath.name} exited {code}: " + "\n".join(tail))
        finally:
            stop_owned(process)
    return logpath.read_text(errors="replace")


def download(url, destination, expected_sha256, budget_s=1800):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for candidate in (destination, destination.with_suffix(destination.suffix + ".part")):
        if candidate.exists() and sha256(candidate) == expected_sha256:
            if candidate != destination:
                candidate.replace(destination)
            print(f"Verified cached {destination.name}", flush=True)
            return
    if destination.exists():
        raise ValueError(f"Cached {destination.name} has the wrong SHA256; remove it and retry")
    partial = destination.with_suffix(destination.suffix + ".part")
    run_bounded(["curl", "--fail", "--location", "--proto", "=https", "--proto-redir", "=https",
                 "--connect-timeout", "15", "--max-time", str(budget_s), "--retry", "1",
                 "--retry-max-time", "60", "--speed-limit", "1024", "--speed-time", "60",
                 "--continue-at", "-", "--output", partial, url],
                destination.parent / "download.log", budget_s + 20)
    if sha256(partial) != expected_sha256:
        partial.unlink()
        raise ValueError("Downloaded model SHA256 mismatch; partial download removed")
    partial.replace(destination)


def preflight(cache):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("This Day 18 launcher requires an Apple Silicon Mac running macOS")
    missing = [tool for tool in ("git", "cmake", "clang", "curl") if not shutil.which(tool)]
    if missing:
        raise RuntimeError("Missing build tools: " + ", ".join(missing) +
                           ". Install those prerequisites before running again")
    cache.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(cache).free < 10 * 1024 ** 3:
        raise RuntimeError("At least 10 GiB free disk is required for source, build and model files")


def validate_lock(lock):
    expected = {"alias": ALIAS, "context_per_slot": CONTEXT, "threads": 4,
                "batch_size": 512, "ubatch_size": 128}
    if lock.get("serving") != expected:
        raise ValueError("Serving lock differs from the fixed Day 18 server settings")
    profiles = [{"name": "f16-serial", "slots": 1, "quantization": "F16"},
                {"name": "f16-batched", "slots": 4, "quantization": "F16"},
                {"name": "q4-batched", "slots": 4, "quantization": "Q4_K_M"}]
    if lock.get("profiles") != profiles:
        raise ValueError("Profile lock differs from the three fixed Day 18 profiles")


def prepare(root, cache, resultdir, lock):
    preflight(cache)
    budgets = lock["budgets_s"]
    source = cache / "llama.cpp"
    build = cache / "build"
    modeldir = cache / "models"
    modeldir.mkdir(exist_ok=True)
    commit = lock["runtime"]["commit"]
    if not (source / ".git").exists():
        run_bounded(["git", "init", source], resultdir / "git-init.log", 30)
    try:
        head = run_bounded(["git", "-C", source, "rev-parse", "HEAD"],
                           resultdir / "git-head.log", 30).strip()
    except RuntimeError:
        head = ""
    if head != commit:
        run_bounded(["git", "-C", source, "fetch", "--depth", "1",
                     lock["runtime"]["repository"], commit], resultdir / "git-fetch.log", budgets["git"])
        run_bounded(["git", "-C", source, "checkout", "--detach", "FETCH_HEAD"],
                    resultdir / "git-checkout.log", 30)
    head = run_bounded(["git", "-C", source, "rev-parse", "HEAD"],
                       resultdir / "git-head.log", 30).strip()
    if head != commit:
        raise ValueError("llama.cpp source commit does not match the lock")
    run_bounded(["git", "-C", source, "fsck", "--strict"], resultdir / "git-fsck.log", budgets["git"])
    run_bounded(["git", "-C", source, "diff", "HEAD", "--exit-code"],
                resultdir / "git-diff.log", 30)
    status = run_bounded(["git", "-C", source, "status", "--porcelain", "--untracked-files=all"],
                         resultdir / "git-status.log", 30)
    if status.strip():
        raise ValueError("Cached llama.cpp checkout contains modified or untracked files")
    run_bounded(["git", "-C", source, "archive", "--format=tar", "--output",
                 cache / "source.tar", "HEAD"], resultdir / "git-archive.log", 60)
    source_hash = sha256(cache / "source.tar")
    run_bounded(["cmake", "-S", source, "-B", build, *lock["runtime"]["cmake_flags"]],
                resultdir / "configure.log", budgets["configure"])
    run_bounded(["cmake", "--build", build, "--config", "Release", "--parallel", "4",
                 "--target", "llama-server", "llama-quantize"], resultdir / "build.log", budgets["build"])
    shutil.copyfile(build / "CMakeCache.txt", resultdir / "CMakeCache.txt")
    binary = build / "bin" / "llama-server"
    quantizer = build / "bin" / "llama-quantize"
    version = run_bounded([binary, "--version"], resultdir / "runtime-version.log", 30)
    if commit[:7] not in version:
        raise ValueError("Built server does not report the pinned source commit")
    model = lock["model"]
    f16 = modeldir / model["filename"]
    url = f"https://huggingface.co/{model['id']}/resolve/{model['revision']}/{model['filename']}"
    print("Downloading/verifying official F16 model (3.56 GB); interrupted downloads can resume", flush=True)
    try:
        download(url, f16, model["sha256"], budgets["download"])
    finally:
        for name in ("download.log", "download.command.json"):
            if (modeldir / name).exists():
                shutil.copyfile(modeldir / name, resultdir / name)
    if f16.stat().st_size != model["bytes"]:
        raise ValueError("Official F16 model has the wrong file size")
    q4 = modeldir / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
    quantizer_hash = sha256(quantizer)
    quantize_argv = [str(quantizer), str(f16), str(q4.with_suffix(".part.gguf")),
                     model["quantization"], "4"]
    provenance = {"parent_sha256": model["sha256"], "quantizer_sha256": quantizer_hash,
                  "runtime_commit": commit, "quantization": model["quantization"], "argv": quantize_argv}
    quantization_record = modeldir / "quantization.json"
    previous = json.loads(quantization_record.read_text()) if quantization_record.exists() else {}
    if not (q4.exists() and all(previous.get(k) == v for k, v in provenance.items())
            and sha256(q4) == previous.get("sha256")):
        partial = q4.with_suffix(".part.gguf")
        run_bounded(quantize_argv, resultdir / "quantize.log", budgets["quantize"])
        with partial.open("rb") as stream:
            header = stream.read(4)
        if partial.stat().st_size < 100_000_000 or header != b"GGUF":
            raise ValueError("Quantizer did not produce a valid GGUF file")
        partial.replace(q4)
        save_json(quantization_record, {**provenance, "sha256": sha256(q4)})
    metadata = {"runtime_commit": commit, "source_archive_sha256": source_hash,
                "lock_sha256": sha256(root / "configs" / "local-runtime-lock.json"),
                "server_sha256": sha256(binary), "quantizer_sha256": quantizer_hash,
                "runtime_version": version.strip(), "f16_sha256": sha256(f16), "q4_sha256": sha256(q4),
                "model_id": model["id"], "model_revision": model["revision"],
                "quantization": json.loads(quantization_record.read_text())}
    save_json(cache / "prepared.json", metadata)
    save_json(resultdir / "prepared.json", metadata)
    return metadata


def server_command(binary, model, slots, port):
    # This pinned runtime hides Metal offload messages below verbosity 4.
    return [str(binary), "--model", str(model), "--alias", ALIAS, "--host", "127.0.0.1",
            "--port", str(port), "--parallel", str(slots), "--ctx-size", str(CONTEXT * slots),
            "--kv-unified-per-slot", str(CONTEXT), "--threads", "4", "--threads-batch", "4",
            "--batch-size", "512", "--ubatch-size", "128", "--gpu-layers", "all", "--fit", "off",
            "--cont-batching" if slots > 1 else "--no-cont-batching", "--cache-ram", "0",
            "--slots", "--no-webui", "--metrics", "--log-verbosity", "4"]


def get_json(port, path, timeout_s=3):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"{path}: HTTP {response.status}")
        return json.loads(response.read(2 * 1024 * 1024))
    finally:
        connection.close()


def validate_server_observation(props, slots_payload, models_payload, log_text, slots):
    if props.get("total_slots") != slots:
        raise ValueError("Observed server slot count differs from the requested profile")
    if props.get("default_generation_settings", {}).get("n_ctx") != CONTEXT:
        raise ValueError("Observed default context differs from the requested context per slot")
    if not isinstance(slots_payload, list) or len(slots_payload) != slots:
        raise ValueError("Server did not expose the expected slots")
    contexts = [slot.get("n_ctx") for slot in slots_payload]
    if contexts != [CONTEXT] * slots:
        raise ValueError(f"Effective context per slot differs from {CONTEXT}: {contexts}")
    aliases = [item.get("id") for item in models_payload.get("data", [])]
    if ALIAS not in aliases:
        raise ValueError("Server model alias differs from the requested model")
    offloaded = re.search(r"\bload_tensors:\s+offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU\b", log_text)
    devices = set(re.findall(r"\bllama_prepare_model_devices:\s+using device\s+"
                             r"(MTL\d+|Metal)\s+\([^\n)]+\)", log_text))
    # Newer Metal builds call weight buffers MTL0[_Mapped/_Private].
    buffers = re.findall(r"\bload_tensors:\s+(MTL\d+|Metal)(?:_(?:Mapped|Private))?\s+"
                         r"model buffer size\s*=\s*(\d+(?:\.\d+)?)\s+MiB\b", log_text)
    metal_buffer = any(device in devices and float(size) > 0 for device, size in buffers)
    if (not offloaded or not 0 < int(offloaded.group(1)) == int(offloaded.group(2))
            or not metal_buffer):
        raise ValueError("Startup log does not prove real Metal layer offload")
    return {"total_slots": slots, "context_per_slot": CONTEXT,
            "offloaded_layers": int(offloaded.group(1)), "model_layers": int(offloaded.group(2)),
            "alias": ALIAS, "accelerator": "Apple Metal"}


def format_prompt(prompt):
    return ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n")


def verify(root, cache, resultdir, lock):
    from inference_lab.benchmark import DEFAULTS, run_benchmark

    prepared = json.loads((cache / "prepared.json").read_text())
    if prepared["lock_sha256"] != sha256(root / "configs" / "local-runtime-lock.json"):
        raise ValueError("Runtime lock changed; run prepare again")
    binary = cache / "build" / "bin" / "llama-server"
    models = {"F16": cache / "models" / lock["model"]["filename"],
              "Q4_K_M": cache / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"}
    for path, expected in ((binary, prepared["server_sha256"]),
                           (models["F16"], prepared["f16_sha256"]),
                           (models["Q4_K_M"], prepared["q4_sha256"])):
        if sha256(path) != expected:
            raise ValueError(f"{path.name} integrity failed; run prepare again")
    save_json(resultdir / "prepared.json", prepared)
    deadline = time.monotonic() + lock["budgets_s"]["verify"]
    completed = []
    promptfile = resultdir / "smoke-prompts.jsonl"
    promptfile.write_text(json.dumps({"prompt": "Reply with one sentence about the Moon."}) + "\n")
    for profile in lock["profiles"]:
        if profile["name"] not in PROFILES:
            raise ValueError("Unknown local profile")
        case = resultdir / profile["name"]
        case.mkdir()
        slots = profile["slots"]
        model = models[profile["quantization"]]
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        argv = server_command(binary, model, slots, port)
        save_json(case / "command.json", argv)
        print(f"{profile['name']}: starting native Metal server (limit 120s)", flush=True)
        with (case / "server.log").open("wb") as log:
            process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, env=clean_environment())
            timer = None
            try:
                startup_deadline = min(deadline, time.monotonic() + lock["budgets_s"]["startup"])
                next_notice = time.monotonic() + 15
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f"{profile['name']}: server exited; see server.log")
                    if time.monotonic() >= startup_deadline:
                        raise TimeoutError(f"{profile['name']}: startup exceeded its time budget")
                    try:
                        if get_json(port, "/health").get("status") == "ok":
                            break
                    except (OSError, ValueError, http.client.HTTPException):
                        pass
                    if time.monotonic() >= next_notice:
                        tail = (case / "server.log").read_text(errors="replace").splitlines()[-1:]
                        print(f"{profile['name']}: loading; {tail[0][-180:] if tail else 'waiting for health'}", flush=True)
                        next_notice = time.monotonic() + 15
                    time.sleep(0.5)
                props, observed_slots, observed_models = [get_json(port, path)
                                                          for path in ("/props", "/slots", "/v1/models")]
                save_json(case / "props.json", props)
                save_json(case / "slots.json", observed_slots)
                save_json(case / "models.json", observed_models)
                observation = validate_server_observation(props, observed_slots, observed_models,
                                                           (case / "server.log").read_text(errors="replace"), slots)
                save_json(case / "observation.json", observation)
                environment = {"runtime_kind": "native_metal", "model_id": lock["model"]["id"],
                               "model_revision": lock["model"]["revision"], "model_sha256": sha256(model),
                               "quantization": profile["quantization"], "runtime_commit": prepared["runtime_commit"],
                               "accelerator": "Apple Metal", "profile": profile["name"], "slots": slots,
                               "context_per_slot": CONTEXT, "cache_prompt": False,
                               "prompt_template": "qwen2.5-chatml"}
                budget = min(lock["budgets_s"]["case"], deadline - time.monotonic())
                if budget <= 0:
                    raise TimeoutError("Overall verification budget exhausted")
                expired = threading.Event()

                def expire():
                    expired.set()
                    stop_owned(process)

                timer = threading.Timer(budget, expire)
                timer.daemon = True
                timer.start()
                count = 0
                journal_lock = threading.Lock()

                def journal(result):
                    nonlocal count
                    with journal_lock:
                        with (case / "requests.jsonl").open("a") as stream:
                            stream.write(json.dumps(asdict(result), allow_nan=False) + "\n")
                            stream.flush()
                            os.fsync(stream.fileno())
                        count += 1
                        print(f"{profile['name']}: completed {count}/5; "
                              f"{'OK' if result.success else result.error}", flush=True)

                artifact = run_benchmark({**DEFAULTS, "base_url": f"http://127.0.0.1:{port}", "model": ALIAS,
                                          "backend": "llama_cpp", "label": profile["name"],
                                          "num_requests": 4, "concurrency": slots, "max_tokens": 16,
                                          "warmup_requests": 1, "timeout_s": lock["budgets_s"]["request"],
                                          "ignore_eos": False, "workload": str(promptfile),
                                          "comparison_group": "day18-native-metal-smoke"},
                                         environment=environment, on_result=journal,
                                         prompt_formatter=format_prompt)
                save_json(case / "raw.json", artifact)
                if expired.is_set() or artifact["summary"]["failed"]:
                    raise RuntimeError(f"{profile['name']}: request failure or case timeout")
                completed.append(profile["name"])
                save_json(resultdir / "progress.json", {"completed_profiles": completed})
            finally:
                if timer is not None:
                    timer.cancel()
                stop_owned(process)
    if completed != list(PROFILES):
        raise ValueError("All three profiles must complete before PASS")
    return {"completed_profiles": completed, "request_count": 12, "warmup_count": 3,
            "scope": "Native Apple Metal streaming compatibility smoke, not a performance or quality study",
            "unverified": ["NVIDIA/CUDA", "AWQ", "GPU Kubernetes", "repeated performance comparisons"]}


def export_results(resultdir):
    archive = resultdir.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as output:
        for path in sorted(resultdir.rglob("*")):
            if path.is_file():
                output.write(path, str(path.relative_to(resultdir.parent)))
    return archive


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "verify"))
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache" / "local-inference")
    parser.add_argument("--results", type=Path)
    args = parser.parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    resultdir = (args.results or ROOT / "results" / f"local-{args.action}-{stamp}").resolve()
    resultdir.mkdir(parents=True, exist_ok=False)
    state = {"action": args.action, "status": "running", "started_at": stamp,
             "launcher_sha256": sha256(Path(__file__)),
             "host": {"system": platform.system(), "machine": platform.machine(),
                      "macos": platform.mac_ver()[0], "python": platform.python_version()},
             "results_directory": str(resultdir)}
    save_json(resultdir / "verification.json", state)
    code = 1
    cache_lock = None
    try:
        args.cache.mkdir(parents=True, exist_ok=True)
        cache_lock = (args.cache / ".lock").open("a")
        try:
            fcntl.flock(cache_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another local Day 18 command is using this cache; close that run first") from None
        lockpath = ROOT / "configs" / "local-runtime-lock.json"
        shutil.copyfile(lockpath, resultdir / "local-runtime-lock.json")
        lock = json.loads(lockpath.read_text())
        validate_lock(lock)
        operation = prepare if args.action == "prepare" else verify
        state["evidence"] = operation(ROOT, args.cache.resolve(), resultdir, lock)
        state["status"] = "prepared" if args.action == "prepare" else "pass"
        code = 0
    except (Exception, KeyboardInterrupt) as error:
        state["status"] = "failed"
        state["error"] = f"{type(error).__name__}: {error}"
        print(state["error"], file=sys.stderr, flush=True)
    finally:
        if cache_lock is not None:
            cache_lock.close()
        state["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_json(resultdir / "verification.json", state)
        archive = export_results(resultdir)
        print(f"{state['status'].upper()}: {archive}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
