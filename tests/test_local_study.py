import copy
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import random
import signal
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

from inference_lab.metrics import RequestResult, percentile, summarize


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("local_study", ROOT / "scripts/local-study.py")
STUDY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STUDY)
CONFIG = json.loads((ROOT / "configs/local-study.json").read_text())
LOCK = json.loads((ROOT / "configs/local-runtime-lock.json").read_text())


class LocalStudyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def test_checked_in_configuration_is_valid_and_uses_three_repetitions(self):
        STUDY.validate_config(copy.deepcopy(CONFIG))
        self.assertEqual(CONFIG["repetitions"], 3)
        self.assertEqual(CONFIG["concurrencies"], [1, 2, 4])
        self.assertEqual(CONFIG["request_candidates"], [12, 24])
        self.assertLessEqual(CONFIG["budgets_s"]["overall"], 900)

    def test_configuration_rejects_unbounded_or_nonfinite_budgets(self):
        for field in CONFIG["budgets_s"]:
            for value in (0, -1, True, float("nan"), float("inf")):
                changed = copy.deepcopy(CONFIG)
                changed["budgets_s"][field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    STUDY.validate_config(changed)

    def test_configuration_rejects_policy_and_identity_drift(self):
        changes = [("repetitions", 2), ("concurrencies", [1, 4]),
                   ("request_candidates", [12, 25]), ("seed", True),
                   ("prompts", []), ("prompts", [" "])]
        for field, value in changes:
            changed = copy.deepcopy(CONFIG)
            changed[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                STUDY.validate_config(changed)
        for key in CONFIG["identities"]:
            changed = copy.deepcopy(CONFIG)
            changed["identities"][key] = "invalid"
            with self.subTest(identity=key), self.assertRaises(ValueError):
                STUDY.validate_config(changed)

    def test_case_order_balances_every_profile_and_concurrency_by_repetition(self):
        plan = STUDY.case_order()
        self.assertEqual(len(plan), 27)
        self.assertEqual(plan, STUDY.case_order())
        expected = Counter((profile, concurrency) for profile in
                           ("f16-serial", "f16-batched", "q4-batched")
                           for concurrency in (1, 2, 4))
        for repetition in (1, 2, 3):
            cases = [row for row in plan if row["repeat"] == repetition]
            self.assertEqual(Counter((row["profile"], row["concurrency"]) for row in cases),
                             expected)
        self.assertEqual(len({(row["repeat"], row["profile"], row["concurrency"])
                              for row in plan}), 27)
        first = [next(row for row in plan if row["repeat"] == repeat)["profile"]
                 for repeat in (1, 2, 3)]
        self.assertEqual(len(set(first)), 3)

    def cache_fixture(self):
        cache = self.directory / "cached-runtime"
        contents = {"source_archive_sha256": ("source.tar", b"source archive fixture"),
                    "server_sha256": ("build/bin/llama-server", b"server fixture"),
                    "quantizer_sha256": ("build/bin/llama-quantize", b"quantizer fixture"),
                    "f16_sha256": ("models/" + LOCK["model"]["filename"], b"GGUF F16 fixture"),
                    "q4_sha256": ("models/qwen2.5-1.5b-instruct-q4_k_m.gguf", b"GGUF Q4 fixture")}
        identities = copy.deepcopy(CONFIG["identities"])
        for key, (name, value) in contents.items():
            path = cache / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
            identities[key] = hashlib.sha256(value).hexdigest()
        lock = copy.deepcopy(LOCK)
        lock["model"]["sha256"] = identities["f16_sha256"]
        lock["model"]["bytes"] = len(contents["f16_sha256"][1])
        prepared = {**identities, "model_id": lock["model"]["id"],
                    "model_revision": lock["model"]["revision"]}
        (cache / "prepared.json").write_text(json.dumps(prepared))
        quantization = {"parent_sha256": identities["f16_sha256"],
                        "sha256": identities["q4_sha256"],
                        "quantizer_sha256": identities["quantizer_sha256"],
                        "runtime_commit": identities["runtime_commit"], "quantization": "Q4_K_M"}
        (cache / "models/quantization.json").write_text(json.dumps(quantization))
        return cache, lock, identities, contents

    def test_cache_verifies_every_cached_file_without_rebuilding_or_downloading(self):
        cache, lock, identities, contents = self.cache_fixture()
        with patch.object(STUDY.local, "run_bounded") as commands, redirect_stdout(io.StringIO()):
            self.assertEqual(STUDY.verify_cache(cache, lock, identities)["q4_sha256"],
                             identities["q4_sha256"])
            for _, (name, value) in contents.items():
                path = cache / name
                path.write_bytes(value[:-1] + b"!")
                with self.subTest(file=name), self.assertRaisesRegex(ValueError, "SHA-256"):
                    STUDY.verify_cache(cache, lock, identities)
                path.write_bytes(value)
        commands.assert_not_called()

    def test_matching_metadata_cannot_hide_bad_size_or_wrong_q4_parent(self):
        cache, lock, identities, _ = self.cache_fixture()
        with redirect_stdout(io.StringIO()):
            lock["model"]["bytes"] += 1
            with self.assertRaisesRegex(ValueError, "byte count"):
                STUDY.verify_cache(cache, lock, identities)
            lock["model"]["bytes"] -= 1
            quantization = json.loads((cache / "models/quantization.json").read_text())
            for key in quantization:
                bad = {**quantization, key: "wrong"}
                (cache / "models/quantization.json").write_text(json.dumps(bad))
                with self.subTest(field=key), self.assertRaisesRegex(ValueError, "derivation"):
                    STUDY.verify_cache(cache, lock, identities)

    def test_cache_rejects_recorded_identity_or_runtime_policy_drift(self):
        cache, lock, identities, _ = self.cache_fixture()
        for key in identities:
            altered = {**identities, key: "0" * len(identities[key])}
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "identity differs"):
                STUDY.verify_cache(cache, lock, altered)
        lock["serving"]["context_per_slot"] = 1024
        with self.assertRaisesRegex(ValueError, "Serving lock"):
            STUDY.verify_cache(cache, lock, identities)

    def test_cache_discovery_respects_explicit_path_and_requires_existing_files(self):
        root = self.directory / "DAY-20-UPLOAD"
        root.mkdir()
        cache, _, _, _ = self.cache_fixture()
        self.assertEqual(STUDY.find_cache(root, cache), cache.resolve())
        sibling = self.directory / "DAY-18-LOCAL 4/.cache/local-inference"
        sibling.mkdir(parents=True)
        (sibling / "prepared.json").write_text("{}")
        with self.assertRaises(RuntimeError):
            STUDY.find_cache(root)
        (sibling / "source.tar").write_bytes(b"source")
        self.assertEqual(STUDY.find_cache(root), sibling.resolve())
        with self.assertRaisesRegex(RuntimeError, "No download or build"):
            STUDY.find_cache(root, self.directory / "missing-explicit-cache")
        self.assertFalse((self.directory / "missing-explicit-cache").exists())

    def test_prompt_sequence_matches_benchmark_rng_and_keeps_tags_in_user_turn(self):
        prompts = CONFIG["prompts"]
        planned = STUDY.prompt_sequence(prompts, 24)
        rng = random.Random(42)
        expected = [STUDY.local.format_prompt(rng.choice(prompts) +
                    f"\nRequest tag: {rng.getrandbits(64):016x}") for _ in range(24)]
        self.assertEqual([row["prompt"] for row in planned], expected)
        self.assertEqual([row["request_id"] for row in planned], list(range(24)))
        self.assertEqual(STUDY.prompt_sequence(prompts, 12), planned[:12])
        self.assertNotEqual(STUDY.prompt_sequence(prompts, 24, 43), planned)
        for row in planned:
            user, assistant = row["prompt"].rsplit("<|im_start|>assistant\n", 1)
            self.assertIn("Request tag: ", user)
            self.assertEqual(assistant, "")

    def pilots(self, duration=1.0):
        return [{"profile": profile, "concurrency": concurrency,
                 "summary": {"duration_s": duration, "failed": 0, "successful": 4}}
                for profile in ("f16-serial", "f16-batched", "q4-batched")
                for concurrency in (1, 4)]

    def test_pilot_freezes_one_shared_count_and_stops_when_budget_cannot_fit(self):
        count, estimate = STUDY.choose_request_count(self.pilots(0.5), 800)
        self.assertEqual(count, 24)
        self.assertLessEqual(estimate["estimated_comparison_s"], estimate["available_comparison_s"])
        self.assertGreater(estimate["factor"], 1)
        self.assertGreater(estimate["reload_cleanup_reserve_s"], 0)
        self.assertEqual(STUDY.choose_request_count(self.pilots(3.0), 800)[0], 12)
        with self.assertRaises(RuntimeError):
            STUDY.choose_request_count(self.pilots(30.0), 800)
        with self.assertRaises(RuntimeError):
            STUDY.choose_request_count(self.pilots(0.5), 1)

    def test_pilot_rejects_failure_duplicates_missing_cells_and_invalid_timings(self):
        invalid = [self.pilots()[:-1], self.pilots() + self.pilots()[:1]]
        for field, value in (("failed", 1), ("successful", 3), ("duration_s", 0),
                             ("duration_s", -1), ("duration_s", float("nan")),
                             ("duration_s", float("inf"))):
            pilot = self.pilots()
            pilot[0]["summary"][field] = value
            invalid.append(pilot)
        for pilot in invalid:
            with self.subTest(pilot=pilot), self.assertRaises(ValueError):
                STUDY.choose_request_count(pilot, 800)
        for remaining in (0, -1, float("nan"), float("inf")):
            with self.subTest(remaining=remaining), self.assertRaises(ValueError):
                STUDY.choose_request_count(self.pilots(), remaining)

    def artifact(self, count=4, duration=1.0, latency=0.1):
        results = [RequestResult(request_id=index, success=True, status_code=200,
                                 prompt_tokens=32, output_tokens=64, ttft_s=latency / 2,
                                 e2e_s=latency, tpot_s=latency / 64, text="fixture streamed answer")
                   for index in range(count)]
        return {"summary": summarize(results, duration, 500, 5000),
                "requests": [asdict(result) for result in results]}

    def test_fixed_output_validation_rejects_missing_duplicate_or_failed_completions(self):
        artifact = self.artifact()
        STUDY.validate_case(artifact, 4)
        failures = []
        missing = copy.deepcopy(artifact)
        missing["requests"].pop()
        failures.append(missing)
        for key, value in (("request_id", 1), ("success", False), ("output_tokens", 63),
                           ("text", ""), ("prompt_tokens", None)):
            changed = copy.deepcopy(artifact)
            changed["requests"][0][key] = value
            failures.append(changed)
        for key, value in (("failed", 1), ("successful", 3), ("duration_s", 0),
                           ("duration_s", float("nan"))):
            changed = copy.deepcopy(artifact)
            changed["summary"][key] = value
            failures.append(changed)
        for artifact in failures:
            with self.subTest(artifact=artifact), self.assertRaises(ValueError):
                STUDY.validate_case(artifact, 4)

    def records(self):
        return [{**row, **self.artifact(duration=row["repeat"], latency=10 ** (row["repeat"] - 3))}
                for row in STUDY.case_order()]

    def test_summary_retains_run_values_and_does_not_pool_requests(self):
        records = self.records()
        before = copy.deepcopy(records)
        summary = STUDY.summarize_runs(records)
        self.assertEqual(len(summary), 9)
        for cell in summary:
            self.assertEqual(cell["repetitions"], 3)
            selected = [row for row in records if row["profile"] == cell["profile"] and
                        row["concurrency"] == cell["concurrency"]]
            e2e = cell["metrics"]["e2e_p95_ms"]
            self.assertEqual(e2e, {"values": [10.0, 100.0, 1000.0],
                                   "median": 100.0, "min": 10.0, "max": 1000.0})
            pooled = percentile([request["e2e_s"] * 1000 for row in selected
                                 for request in row["requests"]], 95)
            self.assertNotEqual(e2e["median"], pooled)
            tokens = cell["metrics"]["output_tokens_per_second"]
            self.assertEqual(tokens["values"], [256.0, 128.0, 256 / 3])
            self.assertEqual(tokens["median"], 128.0)
        self.assertEqual(records, before)

    def test_summary_rejects_incomplete_duplicate_failed_or_nonfinite_runs(self):
        records = self.records()
        invalid = [records[:-1], records[:-1] + [copy.deepcopy(records[0])]]
        for field, value in (("failed", 1), ("output_tokens_per_second", None),
                             ("output_tokens_per_second", float("inf"))):
            changed = copy.deepcopy(records)
            changed[0]["summary"][field] = value
            invalid.append(changed)
        for recordset in invalid:
            with self.subTest(records=recordset), self.assertRaises(ValueError):
                STUDY.summarize_runs(recordset)

    def test_main_exports_partial_journal_and_failure_on_timeout_or_interrupt(self):
        cache = self.directory / "cache"
        cache.mkdir()
        for index, error in enumerate((TimeoutError("case budget"), KeyboardInterrupt("cancelled"))):
            result = self.directory / f"partial-{index}"
            def interrupted_execution(cache, resultdir, config, lock):
                (resultdir / "requests.jsonl").write_text('{"request_id":0,"success":true}\n')
                raise error
            with patch.object(STUDY.platform, "system", return_value="Darwin"), \
                    patch.object(STUDY.platform, "machine", return_value="arm64"), \
                    patch.object(STUDY, "find_cache", return_value=cache), \
                    patch.object(STUDY, "execute", side_effect=interrupted_execution), \
                    redirect_stdout(io.StringIO()):
                code = STUDY.main(["run", "--results", str(result)])
            self.assertEqual(code, 1)
            state = json.loads((result / "verification.json").read_text())
            self.assertEqual(state["status"], "fail")
            self.assertIn(type(error).__name__, state["error"])
            with zipfile.ZipFile(result.with_suffix(".zip")) as archive:
                self.assertIsNone(archive.testzip())
                checksums = json.loads(archive.read(f"{result.name}/checksums.json"))
                self.assertIn("requests.jsonl", checksums)
                for name, digest in checksums.items():
                    self.assertEqual(hashlib.sha256(archive.read(f"{result.name}/{name}")).hexdigest(), digest)

    def test_server_startup_timeout_stops_owned_process_and_records_cleanup(self):
        process = Mock(pid=123, returncode=None)
        process.poll.return_value = None
        probe = Mock()
        probe.getsockname.return_value = ("127.0.0.1", 12345)
        def stopped(owned):
            self.assertIs(owned, process)
            process.poll.return_value, process.returncode = -signal.SIGTERM, -signal.SIGTERM
        config = copy.deepcopy(CONFIG)
        config["budgets_s"]["startup"] = 1
        output = self.directory / "server-timeout"
        with patch.object(STUDY.socket, "socket") as socket_factory, \
                patch.object(STUDY.subprocess, "Popen", return_value=process) as popen, \
                patch.object(STUDY.time, "monotonic", side_effect=[0, 0, 2]), \
                patch.object(STUDY, "stop_owned", side_effect=stopped) as stop, \
                redirect_stdout(io.StringIO()):
            socket_factory.return_value.__enter__.return_value = probe
            with self.assertRaisesRegex(TimeoutError, "startup"):
                with STUDY.server(self.directory, output, LOCK["profiles"][0], config, LOCK, 10):
                    self.fail("An unready server must not start measurements")
        stop.assert_called_once_with(process)
        self.assertTrue(popen.call_args.kwargs["start_new_session"])
        self.assertTrue(json.loads((output / "cleanup.json").read_text())["owned_server_stopped"])

    def test_run_case_journals_warmups_separately_and_uses_the_frozen_workload(self):
        from inference_lab import benchmark, client

        process = Mock(pid=123)
        process.poll.return_value = None
        directory = self.directory / "comparison" / "f16-c4"
        timer = Mock()
        def warmup(base_url, model, prompt, max_tokens, timeout, request_id, ignore_eos, **options):
            self.assertEqual(options, {"cache_prompt": False})
            self.assertTrue(ignore_eos)
            self.assertEqual(max_tokens, 64)
            return RequestResult(request_id=request_id, success=True, status_code=200,
                                 prompt_tokens=32, output_tokens=64, ttft_s=0.05, e2e_s=0.1,
                                 text="warmup answer")
        def measured(config, environment, on_result, prompt_formatter):
            self.assertEqual(config["warmup_requests"], 0)
            self.assertEqual(config["num_requests"], 12)
            self.assertEqual(config["concurrency"], 4)
            self.assertEqual(config["max_tokens"], 64)
            self.assertTrue(config["ignore_eos"])
            self.assertFalse(environment["cache_prompt"])
            artifact = self.artifact(12)
            for row in artifact["requests"]:
                on_result(RequestResult(**row))
            return artifact
        with patch.object(STUDY, "capture_command", return_value={"returncode": 0}), \
                patch.object(STUDY.threading, "Timer", return_value=timer), \
                patch.object(client, "request_completion", side_effect=warmup), \
                patch.object(benchmark, "run_benchmark", side_effect=measured), \
                redirect_stdout(io.StringIO()):
            summary = STUDY.run_case(process, 12345, directory, LOCK["profiles"][1],
                                     4, 12, 4, CONFIG, LOCK, STUDY.time.monotonic() + 90)
        self.assertEqual(summary["successful"], 12)
        prompts = json.loads((directory / "prompts.json").read_text())
        self.assertEqual([row["request_id"] for row in prompts["warmup"]], [-1, -2, -3, -4])
        self.assertEqual(prompts["measured"], STUDY.prompt_sequence(CONFIG["prompts"], 12))
        journal = [json.loads(line) for line in (directory / "requests.jsonl").read_text().splitlines()]
        self.assertEqual(sorted(row["request_id"] for row in journal), list(range(-4, 12)))
        raw = json.loads((directory / "raw.json").read_text())
        self.assertEqual(len(raw["requests"]), 12)
        self.assertTrue(all(row["request_id"] >= 0 for row in raw["requests"]))
        self.assertEqual(raw["study_warmup_requests"], 4)
        timer.cancel.assert_called_once()
        timer.join.assert_called_once()

    def test_case_watchdog_retains_raw_results_and_cannot_report_success(self):
        from inference_lab import benchmark, client

        process = Mock(pid=123)
        process.poll.return_value = None
        timer = Mock()
        def watchdog(interval, callback):
            timer.start.side_effect = callback
            return timer
        directory = self.directory / "comparison" / "expired"
        warmup = RequestResult(**{**self.artifact(1)["requests"][0], "request_id": -1})
        with patch.object(STUDY, "capture_command", return_value={"returncode": 0}), \
                patch.object(STUDY.threading, "Timer", side_effect=watchdog), \
                patch.object(STUDY, "stop_owned") as stop, \
                patch.object(client, "request_completion", return_value=warmup), \
                patch.object(benchmark, "run_benchmark", return_value=self.artifact()), \
                redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "watchdog"):
                STUDY.run_case(process, 12345, directory, LOCK["profiles"][0],
                               1, 4, 1, CONFIG, LOCK, STUDY.time.monotonic() + 90)
        stop.assert_called_once_with(process)
        timer.cancel.assert_called_once()
        timer.join.assert_called_once()
        self.assertEqual(len(json.loads((directory / "raw.json").read_text())["requests"]), 4)
        self.assertTrue((directory / "process-rss-after.json").exists())

    def test_complete_execution_freezes_count_before_comparisons_and_closes_all_servers(self):
        result = self.directory / "complete"
        result.mkdir()
        process = Mock(pid=123)
        closed, comparison_calls = [], []
        @contextmanager
        def server(cache, directory, profile, config, lock, deadline):
            try:
                yield process, 12345
            finally:
                closed.append(directory)
        def case(process, port, directory, profile, concurrency, count, warmups,
                 config, lock, deadline):
            if directory.parent.name == "comparisons":
                frozen = json.loads((result / "frozen-plan.json").read_text())
                self.assertEqual(count, frozen["num_requests"])
                self.assertEqual(frozen["max_tokens"], 64)
                self.assertEqual(warmups, 4)
                comparison_calls.append((profile["name"], concurrency, count))
            else:
                self.assertFalse((result / "frozen-plan.json").exists())
                self.assertEqual((count, warmups), (4, 1))
            return self.artifact(count, duration=0.5)["summary"]
        version = {"returncode": 0, "stdout": CONFIG["identities"]["runtime_commit"][:7], "stderr": ""}
        with patch.object(STUDY, "check_day19_vm"), \
                patch.object(STUDY, "host_metadata", return_value={"chip": "test fixture"}), \
                patch.object(STUDY, "verify_cache", return_value=CONFIG["identities"]), \
                patch.object(STUDY, "capture_command", return_value=version), \
                patch.object(STUDY, "server", side_effect=server), \
                patch.object(STUDY, "run_case", side_effect=case), \
                patch.object(STUDY, "run_answers", return_value={"count": 8, "exact_matches": 6}) as answers, \
                redirect_stdout(io.StringIO()):
            report = STUDY.execute(self.directory / "cache", result, CONFIG, LOCK)
        self.assertEqual(len(comparison_calls), 27)
        self.assertEqual({count for _, _, count in comparison_calls}, {24})
        self.assertEqual(len(closed), 12)
        self.assertEqual(answers.call_count, 2)
        self.assertEqual(set(report["paired_answers"]), {"f16-batched", "q4-batched"})
        self.assertEqual(report["comparison_measured_requests"], 648)
        self.assertEqual(report["comparison_warmups"], 108)
        self.assertEqual(len(json.loads((result / "progress.json").read_text())), 27)
        self.assertEqual(len(json.loads((result / "summary.json").read_text())), 9)

    def test_failed_comparison_keeps_frozen_plan_and_completed_progress(self):
        result = self.directory / "incomplete"
        result.mkdir()
        process = Mock(pid=123)
        comparisons, closed = [], []
        @contextmanager
        def server(cache, directory, profile, config, lock, deadline):
            try:
                yield process, 12345
            finally:
                closed.append(directory)
        def case(process, port, directory, profile, concurrency, count, warmups,
                 config, lock, deadline):
            if directory.parent.name == "comparisons":
                comparisons.append(directory)
                if len(comparisons) == 2:
                    raise TimeoutError("fixture case budget")
            return self.artifact(count, duration=0.5)["summary"]
        version = {"returncode": 0, "stdout": CONFIG["identities"]["runtime_commit"][:7], "stderr": ""}
        with patch.object(STUDY, "check_day19_vm"), \
                patch.object(STUDY, "host_metadata", return_value={}), \
                patch.object(STUDY, "verify_cache", return_value=CONFIG["identities"]), \
                patch.object(STUDY, "capture_command", return_value=version), \
                patch.object(STUDY, "server", side_effect=server), \
                patch.object(STUDY, "run_case", side_effect=case), \
                patch.object(STUDY, "run_answers") as answers, \
                redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(TimeoutError, "case budget"):
                STUDY.execute(self.directory / "cache", result, CONFIG, LOCK)
        self.assertEqual(len(comparisons), 2)
        self.assertEqual(len(closed), 4)
        self.assertEqual(len(json.loads((result / "progress.json").read_text())), 1)
        self.assertTrue((result / "frozen-plan.json").exists())
        self.assertFalse((result / "summary.json").exists())
        answers.assert_not_called()

    def test_answer_mismatches_are_recorded_results_and_transport_failure_retains_partial(self):
        from inference_lab import client

        process = Mock(pid=123)
        process.poll.return_value = None
        def answer(base_url, model, prompt, max_tokens, timeout, request_id, ignore_eos, **options):
            self.assertFalse(ignore_eos)
            self.assertFalse(options["cache_prompt"])
            text = STUDY.ANSWER_TASKS[request_id][1] if request_id < 7 else "different answer"
            return RequestResult(request_id=request_id, success=True, status_code=200,
                                 prompt_tokens=16, output_tokens=4, text=text,
                                 ttft_s=0.01, e2e_s=0.02)
        with patch.object(client, "request_completion", side_effect=answer), \
                patch.object(STUDY.threading, "Timer", return_value=Mock()), \
                redirect_stdout(io.StringIO()):
            summary = STUDY.run_answers(process, 12345, self.directory / "answers",
                                        STUDY.time.monotonic() + 90, CONFIG)
        self.assertEqual(summary["count"], 8)
        self.assertEqual(summary["exact_matches"], 7)
        failed = RequestResult(request_id=0, success=False, error="transport failed")
        output = self.directory / "failed-answers"
        with patch.object(client, "request_completion", return_value=failed), \
                patch.object(STUDY.threading, "Timer", return_value=Mock()), \
                redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "partial answers"):
                STUDY.run_answers(process, 12345, output, STUDY.time.monotonic() + 90, CONFIG)
        retained = json.loads((output / "answers.json").read_text())["answers"]
        self.assertEqual(len(retained), 1)
        self.assertFalse(retained[0]["request"]["success"])


if __name__ == "__main__":
    unittest.main()
