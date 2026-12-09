#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import asdict
import http.client
import json
import math
import socket
import threading
import time
from urllib.parse import urlsplit

from inference_lab.client import request_completion


def get_json(base_url, path, timeout):
    url = urlsplit(base_url)
    connection_type = (http.client.HTTPSConnection if url.scheme == "https"
                       else http.client.HTTPConnection)
    connection = connection_type(url.hostname, url.port, timeout=timeout)
    response = timer = None
    started = time.monotonic()
    try:
        connection.connect()
        stream_socket = connection.sock

        def expire():
            try:
                stream_socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError(f"{path}: time budget exceeded")
        timer = threading.Timer(remaining, expire)
        timer.daemon = True
        timer.start()
        connection.request("GET", path, headers={"Accept": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"{path}: HTTP {response.status}")
        body = response.read(2 * 1024 * 1024 + 1)
        if len(body) > 2 * 1024 * 1024:
            raise ValueError(f"{path}: response exceeds 2 MiB")
        if time.monotonic() - started > timeout:
            raise TimeoutError(f"{path}: time budget exceeded")
        value = json.loads(body)
        if not isinstance(value, dict):
            raise ValueError(f"{path}: expected a JSON object")
        return value
    finally:
        if timer:
            timer.cancel()
        if response is not None:
            response.close()
        connection.close()


def format_prompt(request_id):
    return ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. "
            "You are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nReply with one sentence about the Moon.\n"
            f"Request tag: day19-{request_id}<|im_end|>\n"
            "<|im_start|>assistant\n")


def validate_observations(observations, expected_model, expected_model_path):
    if observations["health"].get("status") != "ok":
        raise ValueError("server health is not ok")
    models = observations["models"].get("data")
    if not isinstance(models, list) or any(not isinstance(item, dict) for item in models):
        raise ValueError("server model list is malformed")
    if expected_model not in [item.get("id") for item in models]:
        raise ValueError("server did not expose the expected model alias")
    props = observations["props"]
    if props.get("model_alias") != expected_model:
        raise ValueError("server properties have a different model alias")
    if type(props.get("total_slots")) is not int or props["total_slots"] != 1:
        raise ValueError("expected exactly one server slot")
    settings = props.get("default_generation_settings")
    context = settings.get("n_ctx") if isinstance(settings, dict) else None
    if type(context) is not int or context < 2048:
        raise ValueError("effective context is smaller than 2048 tokens")
    if expected_model_path is not None and props.get("model_path") != expected_model_path:
        raise ValueError("server model path differs from the mounted model")


def verify(base_url="http://day19-model:8000", expected_model="inference-model",
           expected_model_path=None, timeout=60):
    report = {"status": "fail", "scope": "CPU Kubernetes Service streaming smoke",
              "base_url": base_url, "expected_model": expected_model,
              "observations": {}, "requests": []}
    try:
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout) or not 0 < timeout <= 150):
            raise ValueError("timeout must be greater than zero and at most 150 seconds")
        url = urlsplit(base_url)
        if (url.scheme not in ("http", "https") or not url.hostname or url.username
                or url.password or url.query or url.fragment or url.path not in ("", "/")):
            raise ValueError("base URL must be an HTTP(S) origin without credentials")
        if not isinstance(expected_model, str) or not expected_model.strip():
            raise ValueError("expected model must be nonempty text")
        if expected_model_path is not None and (not isinstance(expected_model_path, str)
                                                or not expected_model_path.strip()):
            raise ValueError("expected model path must be nonempty text when supplied")
        deadline = time.monotonic() + timeout

        def remaining():
            value = deadline - time.monotonic()
            if value <= 0:
                raise TimeoutError("verification exceeded its total time budget")
            return value

        for name, path in (("health", "/health"), ("models", "/v1/models"), ("props", "/props")):
            report["observations"][name] = get_json(base_url, path, min(5, remaining()))
        validate_observations(report["observations"], expected_model, expected_model_path)
        for request_id in range(2):
            prompt = format_prompt(request_id)
            result = request_completion(base_url=base_url, model=expected_model, prompt=prompt,
                                        max_tokens=16, timeout_s=remaining(),
                                        request_id=request_id, cache_prompt=False)
            report["requests"].append({"prompt": prompt, "max_tokens": 16,
                                       "temperature": 0, "cache_prompt": False,
                                       "result": asdict(result)})
            if not result.success:
                raise ValueError(f"request {request_id}: {result.error}")
            if (result.status_code != 200 or not result.text.strip()
                    or any(type(value) is not int or value <= 0
                           for value in (result.prompt_tokens, result.output_tokens))):
                raise ValueError(f"request {request_id}: invalid text or token usage")
            remaining()
        report["status"] = "pass"
    except (OSError, ValueError, TypeError, http.client.HTTPException) as error:
        report["error"] = f"{type(error).__name__}: {error}"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify in-cluster CPU model serving")
    parser.add_argument("--base-url", default="http://day19-model:8000")
    parser.add_argument("--model", default="inference-model")
    parser.add_argument("--model-path")
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args(argv)
    report = verify(args.base_url, args.model, args.model_path, args.timeout)
    print(json.dumps(report, allow_nan=False))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
