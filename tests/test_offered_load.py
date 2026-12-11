from __future__ import annotations

import contextlib
import hashlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from inference_lab import offered_load
from inference_lab.metrics import RequestResult


class VirtualClock:
    def __init__(self, sleep_pause=0.0, initial_pause=0.0):
        self.now = 0.0
        self.sleep_pause = sleep_pause
        self.initial_pause = initial_pause
        self.reads = 0

    def __call__(self):
        self.reads += 1
        if self.reads == 2:
            self.now += self.initial_pause
        return self.now

    def sleep(self, seconds):
        if seconds < 0:
            raise AssertionError("negative sleep")
        self.now += seconds + self.sleep_pause
        self.sleep_pause = 0.0


class ScheduledFuture:
    def __init__(self, owner, function, args, kwargs, request_id):
        self.owner = owner
        self.function, self.args, self.kwargs = function, args, kwargs
        self.start = owner.clock.now + owner.start_delays.get(request_id, 0.0)
        self.finish = self.start + owner.durations.get(request_id, owner.duration)
        self.resolved = False

    def done(self):
        return self.owner.clock.now + 1e-10 >= self.finish

    def result(self):
        if not self.done():
            raise AssertionError("the scheduler blocked on an unfinished future")
        if not self.resolved:
            scheduler_time = self.owner.clock.now
            self.owner.clock.now = self.start
            try:
                self.value = self.function(*self.args, **self.kwargs)
            except BaseException as error:
                self.error = error
            finally:
                self.owner.clock.now = max(scheduler_time, self.owner.clock.now)
                self.resolved = True
        if hasattr(self, "error"):
            raise self.error
        return self.value


class ScheduledExecutor:
    def __init__(self, clock, duration, durations=None, start_delays=None):
        self.clock, self.duration = clock, duration
        self.durations = durations or {}
        self.start_delays = start_delays or {}
        self.futures = []
        self.submissions = []
        self.peak = 0

    def __call__(self, max_workers):
        self.max_workers = max_workers
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def submit(self, function, *args, **kwargs):
        request_id = next(value for value in args if type(value) is int)
        active = sum(not future.done() for future in self.futures)
        if active >= self.max_workers:
            raise AssertionError("a request was queued beyond the inflight cap")
        self.peak = max(self.peak, active + 1)
        self.submissions.append((request_id, self.clock.now))
        future = ScheduledFuture(self, function, args, kwargs, request_id)
        self.futures.append(future)
        return future


class OfferedLoadTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.workload = self.root / "prompts.jsonl"
        self.rows = [{"prompt": "Explain batching."}, {"prompt": "Explain latency."}]
        self.workload.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        self.config = {**offered_load.DEFAULTS, "workload": str(self.workload),
                       "num_requests": 4, "rate_rps": 2.0,
                       "max_inflight": 2, "warmup_requests": 0}

    def run_virtual(self, config=None, *, duration=0.1, durations=None,
                    start_delays=None, clock=None, failures=(), crashes=(),
                    environment=None, formatter=None):
        clock = clock or VirtualClock()
        executor = ScheduledExecutor(clock, duration, durations, start_delays)
        calls = []
        health = Mock()

        def request(base, model, prompt, tokens, timeout, request_id, ignore_eos, **options):
            calls.append((request_id, prompt, options))
            elapsed = (durations or {}).get(request_id, duration)
            clock.now += elapsed
            if request_id in crashes:
                raise RuntimeError("fixture worker failure")
            return RequestResult(
                request_id=request_id, success=request_id not in failures,
                status_code=503 if request_id in failures else 200,
                error="HTTP 503" if request_id in failures else None,
                prompt_tokens=12, output_tokens=4,
                ttft_s=elapsed / 4, e2e_s=elapsed, text="fixture reply",
            )

        result = offered_load.run_offered_load(
            config or self.config, environment=environment, request_fn=request,
            clock=clock, sleep=clock.sleep, executor_factory=executor,
            health_check=health, prompt_formatter=formatter,
        )
        return result, executor, calls, health

    def assert_accounting(self, result):
        summary = result["arrival_summary"]
        self.assertEqual(summary["scheduled"], sum(summary[key] for key in
                         ("scheduler_missed", "client_inflight_rejected", "successful", "failed")))
        self.assertEqual(summary["admitted"], summary["successful"] + summary["failed"])
        self.assertEqual(len(result["arrivals"]), summary["scheduled"])
        self.assertEqual([row["request_id"] for row in result["arrivals"]],
                         list(range(summary["scheduled"])))

    def test_fixed_arrival_schedule_is_separate_from_closed_loop_schema(self):
        result, executor, _, health = self.run_virtual()
        self.assert_accounting(result)
        self.assertEqual(result["schema_kind"], "offered_load")
        self.assertTrue(result["synthetic"])
        self.assertNotIn("summary", result)
        self.assertNotIn("concurrency", result["config"])
        self.assertEqual([row["scheduled_offset_s"] for row in result["arrivals"]],
                         [0.0, 0.5, 1.0, 1.5])
        self.assertEqual([request_id for request_id, _ in executor.submissions], list(range(4)))
        self.assertEqual(result["arrival_summary"]["window_s"], 2.0)
        self.assertEqual(result["admitted_summary"]["attempted"], 4)
        health.assert_called_once_with(self.config["base_url"], "mock", self.config["timeout_s"])
        json.dumps(result, allow_nan=False)

    def test_inflight_limit_rejects_arrivals_without_a_hidden_queue(self):
        config = {**self.config, "num_requests": 6, "rate_rps": 4.0}
        result, executor, calls, _ = self.run_virtual(config, duration=2.0)
        self.assert_accounting(result)
        self.assertEqual(executor.peak, 2)
        self.assertEqual(len(executor.submissions), 2)
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["arrival_summary"]["client_inflight_rejected"], 4)
        self.assertTrue(all(row["result"] is None for row in result["arrivals"]
                            if row["outcome"] == "client_inflight_rejected"))

    def test_scheduler_pause_records_missed_slots_without_a_catchup_burst(self):
        config = {**self.config, "num_requests": 8, "rate_rps": 4.0,
                  "max_inflight": 4}
        result, executor, _, _ = self.run_virtual(config, duration=0.01,
                                                clock=VirtualClock(sleep_pause=1.1))
        self.assert_accounting(result)
        self.assertGreaterEqual(result["arrival_summary"]["scheduler_missed"], 3)
        times = [when for _, when in executor.submissions]
        self.assertEqual(len(times), len(set(times)))
        self.assertTrue(all(right - left >= 0.1 for left, right in zip(times, times[1:])))
        missed = [row for row in result["arrivals"] if row["outcome"] == "scheduler_missed"]
        self.assertTrue(all(row["result"] is None for row in missed))

    def test_worker_start_delay_is_included_in_arrival_latency(self):
        result, _, _, _ = self.run_virtual(
            {**self.config, "num_requests": 1}, duration=0.2, start_delays={0: 0.3})
        row = result["arrivals"][0]
        self.assertAlmostEqual(row["decision_offset_s"], 0.0)
        self.assertAlmostEqual(row["worker_started_offset_s"], 0.3)
        self.assertAlmostEqual(row["lateness_s"], 0.3)
        self.assertAlmostEqual(row["result"]["ttft_s"], 0.05)
        self.assertAlmostEqual(row["result"]["e2e_s"], 0.2)
        self.assertAlmostEqual(row["arrival_ttft_s"], 0.35)
        self.assertAlmostEqual(row["arrival_e2e_s"], 0.5)

    def test_failed_and_raising_workers_are_retained_in_accounting(self):
        result, _, _, _ = self.run_virtual(failures={1}, crashes={2})
        self.assert_accounting(result)
        self.assertEqual(result["arrival_summary"]["successful"], 2)
        self.assertEqual(result["arrival_summary"]["failed"], 2)
        failed = [row for row in result["arrivals"] if row["outcome"] == "failed"]
        self.assertEqual({row["request_id"] for row in failed}, {1, 2})
        self.assertIn("fixture worker failure", failed[1]["result"]["error"])
        self.assertEqual(result["admitted_summary"]["error_rate"], 0.5)

    def test_scheduler_lateness_is_not_hidden_in_network_latency(self):
        result, _, _, _ = self.run_virtual(
            {**self.config, "num_requests": 2}, clock=VirtualClock(sleep_pause=0.1))
        row = result["arrivals"][1]
        self.assertAlmostEqual(row["scheduled_offset_s"], 0.5)
        self.assertAlmostEqual(row["decision_offset_s"], 0.6)
        self.assertAlmostEqual(row["worker_started_offset_s"], 0.6)
        self.assertAlmostEqual(row["result"]["ttft_s"], 0.025)
        self.assertAlmostEqual(row["arrival_ttft_s"], 0.125)
        self.assertAlmostEqual(row["arrival_e2e_s"], 0.2)

    def test_warmups_are_sequential_and_excluded_from_the_arrival_window(self):
        result, _, calls, _ = self.run_virtual({**self.config, "warmup_requests": 2})
        self.assertEqual([call[0] for call in calls[:2]], [-1, -2])
        self.assertEqual(result["arrival_summary"]["scheduled"], 4)
        self.assertEqual(result["admitted_summary"]["attempted"], 4)
        self.assertEqual(result["arrivals"][0]["scheduled_offset_s"], 0.0)
        self.assertEqual(result["arrivals"][0]["decision_offset_s"], 0.0)

    def test_seed_prompt_format_and_exact_workload_hash_are_preserved(self):
        before = dict(self.config)
        result, _, calls, _ = self.run_virtual(formatter=lambda value: "<user>" + value + "</user>")
        _, _, repeated, _ = self.run_virtual(formatter=lambda value: "<user>" + value + "</user>")
        _, _, changed, _ = self.run_virtual({**self.config, "seed": self.config["seed"] + 1})
        rng = random.Random(self.config["seed"])
        prompts = {request_id: "<user>" + rng.choice(self.rows)["prompt"] +
                   f"\nRequest tag: {rng.getrandbits(64):016x}" + "</user>"
                   for request_id in range(self.config["num_requests"])}
        self.assertEqual({row[0]: row[1] for row in calls}, prompts)
        self.assertEqual(calls, repeated)
        self.assertNotEqual([row[1] for row in calls], [row[1] for row in changed])
        self.assertEqual(result["config"]["workload_sha256"],
                         hashlib.sha256(self.workload.read_bytes()).hexdigest())
        self.assertEqual(self.config, before)

    def test_an_entirely_missed_window_has_valid_empty_admission_summary(self):
        result, executor, calls, _ = self.run_virtual(clock=VirtualClock(initial_pause=3.0))
        self.assert_accounting(result)
        self.assertEqual(result["arrival_summary"]["scheduler_missed"], 4)
        self.assertEqual(result["admitted_summary"]["attempted"], 0)
        self.assertEqual(result["admitted_summary"]["requests_per_second"], 0)
        self.assertIsNone(result["admitted_summary"]["ttft_ms"]["p95"])
        self.assertEqual(executor.submissions, [])
        self.assertEqual(calls, [])

    def test_throughput_includes_drain_but_arrival_rates_use_the_window(self):
        config = {**self.config, "num_requests": 2, "rate_rps": 2.0}
        result, _, _, _ = self.run_virtual(config, duration=2.0)
        summary = result["arrival_summary"]
        self.assertAlmostEqual(summary["window_s"], 1.0)
        self.assertAlmostEqual(summary["offered_requests_per_second"], 2.0)
        self.assertAlmostEqual(summary["admitted_requests_per_second"], 2.0)
        elapsed = result["admitted_summary"]["duration_s"]
        self.assertGreaterEqual(elapsed, 2.5)
        self.assertAlmostEqual(summary["drain_s"], elapsed - 1.0)
        self.assertAlmostEqual(result["admitted_summary"]["requests_per_second"], 2 / elapsed)
        self.assertAlmostEqual(result["admitted_summary"]["output_tokens_per_second"], 8 / elapsed)

    def test_invalid_bounds_are_rejected_before_workload_or_backend_io(self):
        changes = [
            {"num_requests": 0}, {"num_requests": 1001}, {"num_requests": True},
            {"rate_rps": 0}, {"rate_rps": 101}, {"rate_rps": True},
            {"rate_rps": float("nan")}, {"rate_rps": float("inf")},
            {"max_inflight": 0}, {"max_inflight": 33}, {"max_inflight": True},
            {"timeout_s": 31}, {"timeout_s": True}, {"timeout_s": float("nan")},
            {"num_requests": 1000, "rate_rps": 1}, {"concurrency": 4},
        ]
        for change in changes:
            with self.subTest(change=change):
                config = {**self.config, "workload": str(self.root / "absent"), **change}
                health = Mock()
                with self.assertRaises(ValueError):
                    offered_load.run_offered_load(config, health_check=health)
                health.assert_not_called()
        offered_load.validate_config({**self.config, "num_requests": 1000,
                                      "rate_rps": 100, "max_inflight": 32, "timeout_s": 30})

    def test_invalid_base_urls_are_rejected_before_reading_workload(self):
        for url in ("file:///tmp/model", "http://user:secret@localhost", "http://localhost/bad",
                    "http://localhost?token=secret", "http://localhost/#x", "http://localhost:bad"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                offered_load.run_offered_load({**self.config, "base_url": url,
                                              "workload": str(self.root / "absent")})

    def invoke_main(self, argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return offered_load.main(argv)
            except SystemExit as error:
                return error.code

    def cli_args(self, config=None):
        path = self.root / "config.json"
        path.write_text(json.dumps(config or self.config))
        return ["--config", str(path), "--output", str(self.root / "run.json")]

    def test_plan_is_offline_and_does_not_read_workload_or_environment(self):
        args = self.cli_args({**self.config, "workload": str(self.root / "missing.jsonl")})
        with patch.object(offered_load, "run_offered_load", side_effect=AssertionError("ran requests")):
            code = self.invoke_main([*args, "--plan", "--environment", str(self.root / "absent.json")])
        self.assertEqual(code, 0)
        self.assertFalse((self.root / "run.json").exists())

    def test_existing_output_is_not_overwritten_and_no_run_is_started(self):
        args = self.cli_args()
        output = self.root / "run.json"
        output.write_bytes(b"keep original\n")
        with patch.object(offered_load, "run_offered_load") as run:
            self.assertEqual(self.invoke_main(args), 2)
            self.assertEqual(output.read_bytes(), b"keep original\n")
            output.unlink()
            output.symlink_to(self.root / "missing-target.json")
            self.assertEqual(self.invoke_main(args), 2)
            self.assertTrue(output.is_symlink())
            blocked = self.root / "blocked"
            blocked.write_bytes(b"not a directory\n")
            self.assertEqual(self.invoke_main([*args[:-1], str(blocked / "run.json")]), 2)
            self.assertEqual(blocked.read_bytes(), b"not a directory\n")
        run.assert_not_called()

    def test_cli_retains_success_failure_and_rejection_artifacts_with_exit_status(self):
        for duration, failures, expected in ((0.1, set(), 0), (0.1, {1}, 1), (3.0, set(), 1)):
            with self.subTest(duration=duration, failures=failures):
                args = self.cli_args()
                result, _, _, _ = self.run_virtual(duration=duration, failures=failures)
                with patch.object(offered_load, "run_offered_load", return_value=result):
                    self.assertEqual(self.invoke_main(args), expected)
                saved = json.loads((self.root / "run.json").read_text())
                self.assertEqual(saved["arrival_summary"], result["arrival_summary"])
                (self.root / "run.json").unlink()

    def test_setup_failure_exits_two_without_creating_a_measurement(self):
        args = self.cli_args()
        with patch.object(offered_load, "run_offered_load", side_effect=ValueError("health failed")):
            self.assertEqual(self.invoke_main(args), 2)
        self.assertFalse((self.root / "run.json").exists())

    def test_llama_cpp_requires_metadata_and_keeps_cache_disabled(self):
        environment = {
            "runtime_kind": "native_metal", "accelerator": "Apple Metal",
            "model_id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "model_revision": "a" * 40,
            "model_sha256": "b" * 64, "runtime_commit": "c" * 40,
            "profile": "q4-batched", "quantization": "Q4_K_M", "slots": 4,
            "context_per_slot": 2048, "cache_prompt": False,
        }
        config = {**self.config, "backend": "llama_cpp", "warmup_requests": 1}
        result, _, calls, _ = self.run_virtual(config, environment=environment)
        self.assertFalse(result["synthetic"])
        self.assertEqual(result["environment"]["profile"], "q4-batched")
        self.assertTrue(all(options == {"cache_prompt": False} for _, _, options in calls))
        for invalid in (None, {}, {**environment, "cache_prompt": True}):
            health = Mock()
            with self.subTest(environment=invalid), self.assertRaises(ValueError):
                offered_load.run_offered_load(config, environment=invalid, health_check=health)
            health.assert_not_called()

    def test_bad_workload_and_failed_warmup_produce_no_measured_run(self):
        self.workload.write_text('{"prompt": ""}\n')
        health = Mock()
        with self.assertRaises(ValueError):
            offered_load.run_offered_load(self.config, health_check=health)
        health.assert_not_called()
        self.workload.write_text('{"prompt": "test"}\n')
        with self.assertRaises(ValueError):
            self.run_virtual({**self.config, "warmup_requests": 1}, failures={-1})


if __name__ == "__main__":
    unittest.main()
