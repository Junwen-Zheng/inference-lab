import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from inference_lab.metrics import RequestResult


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("k8s_client", ROOT / "scripts/k8s-client.py")
CLIENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CLIENT)


def frames(*events):
    lines = []
    for event in events:
        value = event if isinstance(event, str) else json.dumps(event)
        lines.extend([("data: " + value + "\n").encode(), b"\n"])
    return lines


def valid_stream():
    return frames({"choices": [{"text": "The Moon orbits Earth."}]},
                  {"choices": [], "usage": {"prompt_tokens": 53, "completion_tokens": 6}},
                  "[DONE]")


class Response:
    def __init__(self, *, body=None, lines=(), status=200):
        self.body = json.dumps(body).encode()
        self.lines = iter(lines)
        self.status = status
        self.reason = "fixture"
        self.closed = False

    def read(self, size):
        return self.body[:size]

    def readline(self):
        return next(self.lines, b"")

    def getheader(self, name, default=None):
        return "text/event-stream"

    def close(self):
        self.closed = True


class KubernetesClientTests(unittest.TestCase):
    def setUp(self):
        self.observations = {"health": {"status": "ok"},
                             "models": {"data": [{"id": "inference-model"}]},
                             "props": {"model_alias": "inference-model", "total_slots": 1,
                                       "model_path": "/models/model.gguf",
                                       "default_generation_settings": {"n_ctx": 2048}}}

    def call(self, first_stream=None, *, observations=None, **kwargs):
        data = observations if observations is not None else self.observations
        responses = [Response(body=data[name]) for name in ("health", "models", "props")]
        responses += [Response(lines=valid_stream() if first_stream is None else first_stream),
                      Response(lines=valid_stream())]
        connections = []
        for response in responses:
            connection = Mock()
            connection.getresponse.return_value = response
            connections.append(connection)
        with patch.object(CLIENT.http.client, "HTTPConnection", side_effect=connections) as factory, \
                patch.object(CLIENT.threading, "Timer"):
            report = CLIENT.verify(expected_model_path="/models/model.gguf", **kwargs)
        for connection in connections[:factory.call_count]:
            connection.close.assert_called_once()
        self.assertTrue(all(response.closed for response in responses[:factory.call_count]))
        return report, connections, factory.call_count

    def test_records_actual_metadata_and_two_strict_stream_results(self):
        report, connections, count = self.call()
        self.assertEqual(report["status"], "pass", report.get("error"))
        self.assertEqual(count, 5)
        self.assertEqual(report["observations"], self.observations)
        self.assertEqual(len(report["requests"]), 2)
        self.assertEqual([entry["result"]["request_id"] for entry in report["requests"]], [0, 1])
        for request_id, connection in enumerate(connections[3:]):
            method, path, body, headers = connection.request.call_args.args
            payload = json.loads(body)
            self.assertEqual((method, path), ("POST", "/v1/completions"))
            self.assertEqual(payload["temperature"], 0)
            self.assertEqual(payload["max_tokens"], 16)
            self.assertIs(payload["cache_prompt"], False)
            self.assertEqual(payload["stream_options"], {"include_usage": True})
            self.assertNotIn("ignore_eos", payload)
            self.assertNotIn("seed", payload)
            self.assertIn(f"Request tag: day19-{request_id}<|im_end|>", payload["prompt"])
            self.assertTrue(payload["prompt"].endswith("<|im_start|>assistant\n"))
            result = report["requests"][request_id]["result"]
            self.assertEqual(result["text"], "The Moon orbits Earth.")
            self.assertEqual((result["prompt_tokens"], result["output_tokens"]), (53, 6))
            self.assertTrue(result["success"])

    def test_unhealthy_wrong_model_context_and_slot_settings_fail_before_generation(self):
        invalid = []
        for key, value in (("model_alias", "wrong"), ("total_slots", 4),
                           ("total_slots", True), ("model_path", "/wrong.gguf"),
                           ("default_generation_settings", {"n_ctx": 1024}),
                           ("default_generation_settings", {"n_ctx": "2048"}),
                           ("default_generation_settings", None)):
            update = copy.deepcopy(self.observations)
            update["props"][key] = value
            invalid.append(update)
        for field, value in (("health", {"status": "loading model"}),
                             ("models", {"data": []}), ("models", {"data": [None]})):
            update = copy.deepcopy(self.observations)
            update[field] = value
            invalid.append(update)
        for observations in invalid:
            with self.subTest(observations=observations):
                report, _, count = self.call(observations=observations)
                self.assertEqual(report["status"], "fail")
                self.assertEqual(count, 3)
                self.assertEqual(report["requests"], [])

    def test_stream_failures_keep_the_failed_result_and_stop_second_request(self):
        streams = [frames({"choices": [{"text": "hello"}]}),
                   frames({"choices": [{"text": "hello"}]}, "[DONE]"),
                   frames("not JSON", "[DONE]"),
                   frames({"choices": [], "usage": {"prompt_tokens": 4,
                                                      "completion_tokens": 1}}, "[DONE]"),
                   frames({"choices": [{"text": "hello"}],
                           "usage": {"prompt_tokens": 4, "completion_tokens": True}}, "[DONE]")]
        for stream in streams:
            with self.subTest(stream=stream):
                report, _, count = self.call(first_stream=stream)
                self.assertEqual(report["status"], "fail")
                self.assertEqual(count, 4)
                self.assertEqual(len(report["requests"]), 1)
                self.assertFalse(report["requests"][0]["result"]["success"])

    def test_whitespace_and_zero_prompt_usage_do_not_pass(self):
        for text, prompt_tokens in (("   ", 4), ("hello", 0)):
            with self.subTest(text=text, prompt_tokens=prompt_tokens):
                stream = frames({"choices": [{"text": text}],
                                 "usage": {"prompt_tokens": prompt_tokens,
                                           "completion_tokens": 1}}, "[DONE]")
                report, _, count = self.call(first_stream=stream)
                self.assertEqual(report["status"], "fail")
                self.assertIn("invalid text or token usage", report["error"])
                self.assertEqual(count, 4)

    def test_bad_options_fail_before_connecting(self):
        options = [{"timeout": value} for value in (0, -1, True, float("nan"), float("inf"), 151)]
        options += [{"base_url": value} for value in ("ftp://x", "http://x/v1", "http://u:p@x",
                                                     "http://x?q=1", "http://x#f")]
        options += [{"expected_model": ""}, {"expected_model_path": ""}]
        for option in options:
            with self.subTest(option=option), patch.object(CLIENT, "get_json") as get:
                report = CLIENT.verify(**option)
                self.assertEqual(report["status"], "fail")
                get.assert_not_called()

    def test_metadata_http_json_and_size_errors_close_connections(self):
        responses = [Response(status=503), Response(body=[]), Response()]
        responses[-1].body = b"broken JSON"
        oversized = Response()
        oversized.body = b" " * (2 * 1024 * 1024 + 1)
        responses.append(oversized)
        for response in responses:
            with self.subTest(status=response.status, body_size=len(response.body)), \
                    patch.object(CLIENT.http.client, "HTTPConnection") as factory, \
                    patch.object(CLIENT.threading, "Timer") as timer:
                factory.return_value.getresponse.return_value = response
                with self.assertRaises(ValueError):
                    CLIENT.get_json("http://day19-model:8000", "/health", 5)
                self.assertTrue(response.closed)
                factory.return_value.close.assert_called_once()
                timer.return_value.cancel.assert_called_once()

    def test_total_budget_stops_after_overdue_request(self):
        clock = [0]

        def complete(**kwargs):
            self.assertEqual(kwargs["timeout_s"], 60)
            clock[0] = 61
            return RequestResult(request_id=0, success=True, status_code=200, text="Moon",
                                 prompt_tokens=2, output_tokens=1)

        with patch.object(CLIENT, "get_json", side_effect=list(self.observations.values())), \
                patch.object(CLIENT, "request_completion", side_effect=complete) as request, \
                patch.object(CLIENT.time, "monotonic", side_effect=lambda: clock[0]):
            report = CLIENT.verify()
        self.assertEqual(report["status"], "fail")
        self.assertIn("total time budget", report["error"])
        self.assertEqual(request.call_count, 1)
        self.assertEqual(len(report["requests"]), 1)

    def test_cli_emits_one_json_object_and_nonzero_status_on_failure(self):
        for status, exit_code in (("pass", 0), ("fail", 1)):
            with self.subTest(status=status), patch.object(CLIENT, "verify", return_value={"status": status}), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                code = CLIENT.main([])
            self.assertEqual(code, exit_code)
            self.assertEqual(output.getvalue().count("\n"), 1)
            self.assertEqual(json.loads(output.getvalue()), {"status": status})


if __name__ == "__main__":
    unittest.main()
