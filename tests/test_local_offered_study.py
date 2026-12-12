import copy
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

from inference_lab.metrics import RequestResult, distribution_ms, summarize


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("local_offered_study", ROOT / "scripts/local-offered-study.py")
CAMPAIGN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CAMPAIGN)
CONFIG = json.loads((ROOT / "configs/local-offered-study.json").read_text())
LOCK = json.loads((ROOT / "configs/local-runtime-lock.json").read_text())
AC_POWER = {"power": {"returncode": 0, "stdout": "Now drawing from 'AC Power'\n"}}


class LocalOfferedStudyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def artifact(self, rate=0.5, profile=None, outcomes=None):
        profile = profile or LOCK["profiles"][0]
        count = int(rate * CONFIG["window_s"])
        outcomes = outcomes or ["successful"] * count
        arrivals, results = [], []
        for index, outcome in enumerate(outcomes):
            planned = index / rate
            admitted = outcome in ("successful", "failed")
            result = RequestResult(request_id=index, success=outcome == "successful",
                                   status_code=200 if outcome == "successful" else 503,
                                   prompt_tokens=32, output_tokens=64, ttft_s=0.05,
                                   e2e_s=0.1, tpot_s=0.001, text="fixture streamed answer",
                                   error="HTTP 503" if outcome == "failed" else None)
            arrivals.append({"request_id": index, "scheduled_offset_s": planned,
                             "decision_offset_s": planned, "decision_lateness_s": 0.0,
                             "outcome": outcome, "worker_started_offset_s": planned if admitted else None,
                             "completed_offset_s": planned + 0.1 if admitted else None,
                             "lateness_s": 0.0 if admitted else None,
                             "arrival_ttft_s": 0.05 if admitted else None,
                             "arrival_e2e_s": 0.1 if admitted else None,
                             "result": asdict(result) if admitted else None})
            if admitted:
                results.append(result)
        counts = Counter(outcomes)
        environment = CAMPAIGN.environment_for(profile, CONFIG, LOCK)
        offered_config = {**CAMPAIGN.offered.DEFAULTS, "backend": "llama_cpp",
                          "num_requests": count, "rate_rps": rate, "max_inflight": 4,
                          "max_tokens": 64, "timeout_s": 20, "ignore_eos": True,
                          "warmup_requests": 0, "seed": 42,
                          "comparison_group": CAMPAIGN.GROUP}
        return {"schema_version": 1, "schema_kind": "offered_load", "synthetic": False,
                "backend": "llama_cpp", "model": CAMPAIGN.local.ALIAS,
                "config": offered_config, "environment": environment,
                "arrival_summary": {
                    "scheduled": count, "admitted": len(results),
                    "successful": counts["successful"], "failed": counts["failed"],
                    "scheduler_missed": counts["scheduler_missed"],
                    "client_inflight_rejected": counts["client_inflight_rejected"],
                    "window_s": CONFIG["window_s"], "drain_s": 0.0,
                    "offered_requests_per_second": rate,
                    "admitted_requests_per_second": len(results) / CONFIG["window_s"],
                    "arrival_ttft_ms": distribution_ms([0.05] * counts["successful"]),
                    "arrival_e2e_ms": distribution_ms([0.1] * counts["successful"])},
                "admitted_summary": summarize(results, CONFIG["window_s"], 500, 5000),
                "arrivals": arrivals}

    def test_checked_in_design_is_bounded_and_reuses_verified_identities(self):
        CAMPAIGN.validate_config(copy.deepcopy(CONFIG))
        self.assertEqual(CONFIG["repetitions"], 3)
        self.assertEqual(CONFIG["rate_rps"], [0.5, 1.0, 2.0])
        self.assertEqual(CONFIG["window_s"], 8)
        self.assertEqual(CONFIG["max_inflight"], 4)
        self.assertEqual(CONFIG["budgets_s"], {"overall": 900, "startup": 120, "case": 50, "request": 20})
        prior = json.loads((ROOT / "configs/local-study.json").read_text())
        self.assertEqual(CONFIG["identities"], prior["identities"])
        self.assertEqual(CONFIG["prompts"], prior["prompts"])

    def test_configuration_rejects_nonfinite_boolean_or_excessive_budgets(self):
        for field, maximum in CONFIG["budgets_s"].items():
            for value in (0, -1, True, float("nan"), float("inf"), maximum + 1):
                changed = copy.deepcopy(CONFIG)
                changed["budgets_s"][field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    CAMPAIGN.validate_config(changed)

    def test_configuration_rejects_design_identity_and_type_drift(self):
        invalid = []
        for key, value in (("repetitions", 2), ("seed", True), ("max_inflight", True),
                           ("max_tokens", 63), ("warmup_requests", 0), ("window_s", 9),
                           ("rate_rps", [0.5, True, 2.0]), ("rate_rps", [0.5, 1.0, float("nan")]),
                           ("prompts", [" "] * 4)):
            changed = copy.deepcopy(CONFIG)
            changed[key] = value
            invalid.append(changed)
        for key in CONFIG["identities"]:
            changed = copy.deepcopy(CONFIG)
            changed["identities"][key] = "0" * len(changed["identities"][key])
            invalid.append(changed)
        for changed in invalid:
            with self.subTest(config=changed), self.assertRaises(ValueError):
                CAMPAIGN.validate_config(changed)

    def test_case_order_balances_every_cell_and_rotates_first_profile(self):
        order = CAMPAIGN.case_order()
        self.assertEqual(order, CAMPAIGN.case_order())
        self.assertEqual(len(order), 27)
        expected = Counter((profile["name"], rate) for profile in LOCK["profiles"]
                           for rate in CONFIG["rate_rps"])
        for repeat in (1, 2, 3):
            self.assertEqual(Counter((row["profile"], row["rate_rps"]) for row in order
                                     if row["repeat"] == repeat), expected)
        self.assertEqual(len({(row["repeat"], row["profile"], row["rate_rps"])
                              for row in order}), 27)
        self.assertEqual(len({next(row for row in order if row["repeat"] == repeat)["profile"]
                              for repeat in (1, 2, 3)}), 3)
        with self.assertRaises(ValueError):
            CAMPAIGN.case_order(2)

    def test_prompt_counts_share_prefixes_and_tags_stay_inside_qwen_user_turn(self):
        full = CAMPAIGN.prompt_sequence(CONFIG["prompts"], 16, CONFIG["seed"])
        for count in (4, 8, 16):
            planned = CAMPAIGN.prompt_sequence(CONFIG["prompts"], count, CONFIG["seed"])
            self.assertEqual(planned, full[:count])
            for row in planned:
                user, assistant = row["prompt"].rsplit("<|im_start|>assistant\n", 1)
                self.assertIn("Request tag: ", user)
                self.assertEqual(assistant, "")

    def test_power_observations_record_ac_battery_unknown_without_blocking(self):
        observations = [(AC_POWER, 'ac'),
                        ({'returncode': 0, 'stdout': "Now drawing from 'AC Power'\n80%; discharging"}, 'ac'),
                        ({'returncode': 0, 'stdout': "Now drawing from 'Battery Power'\n"}, 'battery'),
                        ({}, 'unknown'), ({'power': {}}, 'unknown'),
                        ({'returncode': 1, 'stdout': 'AC Power'}, 'unknown')]
        for index, (metadata, expected) in enumerate(observations):
            original = copy.deepcopy(metadata)
            path = self.directory / f'power-{index}.json'
            with self.subTest(metadata=metadata):
                self.assertEqual(CAMPAIGN.record_power(metadata, path), expected)
                self.assertEqual(json.loads(path.read_text()), {**metadata, 'power_source': expected})
                self.assertEqual(metadata, original)
        for error in (OSError('pmset missing'), subprocess.TimeoutExpired('pmset', 10)):
            with patch.object(CAMPAIGN.study, 'capture_command', side_effect=error):
                observation = CAMPAIGN.capture_power()
            self.assertIsNone(observation['returncode'])
            self.assertIn(type(error).__name__, observation['stderr'])
            self.assertEqual(CAMPAIGN.record_power(observation, self.directory / 'unknown.json'), 'unknown')

    def test_environment_names_actual_metal_profiles_and_disables_prompt_cache(self):
        for profile in LOCK["profiles"]:
            env = CAMPAIGN.environment_for(profile, CONFIG, LOCK)
            self.assertEqual(env["runtime_kind"], "native_metal")
            self.assertEqual(env["profile"], profile["name"])
            self.assertEqual(env["slots"], profile["slots"])
            self.assertEqual(env["quantization"], profile["quantization"])
            self.assertIs(env["cache_prompt"], False)
            self.assertEqual(env["model_sha256"], CONFIG["identities"][
                "f16_sha256" if profile["quantization"] == "F16" else "q4_sha256"])

    def test_case_accepts_client_drops_and_scheduler_misses_as_observed_results(self):
        for outcomes in (None, ["successful", "client_inflight_rejected", "scheduler_missed", "successful"]):
            artifact = self.artifact(outcomes=outcomes)
            CAMPAIGN.validate_case(artifact, 4, LOCK["profiles"][0], CONFIG)

    def test_case_rejects_broken_counts_duplicate_ids_and_missing_arrivals(self):
        invalid = []
        for key, value in (("scheduled", 5), ("admitted", 3), ("successful", 3),
                           ("failed", True), ("scheduler_missed", -1)):
            changed = self.artifact()
            changed["arrival_summary"][key] = value
            invalid.append(changed)
        for key, value in (("request_id", 1), ("request_id", True), ("outcome", "admitted")):
            changed = self.artifact()
            changed["arrivals"][0][key] = value
            invalid.append(changed)
        changed = self.artifact()
        changed["arrivals"].pop()
        invalid.append(changed)
        for artifact in invalid:
            with self.subTest(artifact=artifact), self.assertRaises(ValueError):
                CAMPAIGN.validate_case(artifact, 4)

    def test_case_requires_real_successful_64_token_responses_and_finite_timing(self):
        invalid = [self.artifact(outcomes=["failed", "successful", "successful", "successful"]),
                   self.artifact(outcomes=["scheduler_missed"] * 4)]
        for key, value in (("success", False), ("output_tokens", 63), ("output_tokens", True),
                           ("status_code", 503), ("text", ""), ("prompt_tokens", None),
                           ("ttft_s", float("nan")), ("e2e_s", -1)):
            changed = self.artifact()
            changed["arrivals"][0]["result"][key] = value
            invalid.append(changed)
        for key, value in (("window_s", 0), ("drain_s", float("inf"))):
            changed = self.artifact()
            changed["arrival_summary"][key] = value
            invalid.append(changed)
        for artifact in invalid:
            with self.subTest(artifact=artifact), self.assertRaises(ValueError):
                CAMPAIGN.validate_case(artifact, 4)

    def test_case_rejects_synthetic_or_wrong_runtime_provenance(self):
        invalid = []
        for key, value in (("synthetic", True), ("backend", "mock"), ("schema_kind", "benchmark")):
            changed = self.artifact()
            changed[key] = value
            invalid.append(changed)
        for key, value in (("cache_prompt", True), ("model_sha256", "0" * 64), ("profile", "q4-batched")):
            changed = self.artifact()
            changed["environment"][key] = value
            invalid.append(changed)
        for artifact in invalid:
            with self.subTest(artifact=artifact), self.assertRaises(ValueError):
                CAMPAIGN.validate_case(artifact, 4, LOCK["profiles"][0], CONFIG)

    def test_plan_reads_config_without_discovery_metadata_model_or_results_io(self):
        result = self.directory / "must-not-exist"
        with patch.object(CAMPAIGN, "find_cache") as discover, \
                patch.object(CAMPAIGN.study, "host_metadata") as metadata, \
                patch.object(CAMPAIGN, "execute") as execute, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(CAMPAIGN.main(["plan", "--results", str(result)]), 0)
        plan = json.loads(output.getvalue())
        self.assertEqual(len(plan["order"]), 27)
        self.assertFalse(result.exists())
        discover.assert_not_called()
        metadata.assert_not_called()
        execute.assert_not_called()

    def test_nested_run_copy_discovers_sibling_cache_and_respects_explicit_cache(self):
        run = self.directory / "outputs" / "DAY-25" / "DAY-25-RUN"
        run.mkdir(parents=True)
        cache = self.directory / "outputs" / "DAY-18-LOCAL 4" / ".cache" / "local-inference"
        cache.mkdir(parents=True)
        for name in ("prepared.json", "source.tar"):
            (cache / name).write_text("fixture")
        self.assertEqual(CAMPAIGN.find_cache(run), cache.resolve())
        explicit = self.directory / "explicit-cache"
        explicit.mkdir()
        for name in ("prepared.json", "source.tar"):
            (explicit / name).write_text("fixture")
        self.assertEqual(CAMPAIGN.find_cache(run, explicit), explicit.resolve())
        with self.assertRaisesRegex(RuntimeError, "No download or build"):
            CAMPAIGN.find_cache(run, self.directory / "missing-cache")

    def test_battery_transition_retains_completed_case_and_cancels_watchdog(self):
        process = Mock(pid=123)
        process.poll.return_value = None
        timer = Mock()
        directory = self.directory / "comparisons" / "battery-case"
        battery = {"returncode": 0, "stdout": "Now drawing from 'Battery Power'\n"}
        def measured(config, **kwargs):
            for index in range(4):
                kwargs["request_fn"]("http://127.0.0.1:12345", "inference-model", "prompt",
                                     64, 20, index, True)
            return self.artifact()
        with patch.object(CAMPAIGN.study, "capture_command", side_effect=[AC_POWER["power"], battery]), \
                patch.object(CAMPAIGN.threading, "Timer", return_value=timer), \
                patch.object(CAMPAIGN, "request_completion", side_effect=self.warmup), \
                patch.object(CAMPAIGN.offered, "run_offered_load", side_effect=measured), \
                redirect_stdout(io.StringIO()):
            summary = CAMPAIGN.run_case(process, 12345, directory, LOCK["profiles"][0], 0.5,
                                        CONFIG, LOCK, CAMPAIGN.time.monotonic() + 90)
        self.assertTrue((directory / "raw.json").exists())
        self.assertEqual(len((directory / "requests.jsonl").read_text().splitlines()), 8)
        self.assertEqual(json.loads((directory / "power-after.json").read_text()),
                         {**battery, 'power_source': 'battery'})
        self.assertEqual(summary['power_observations'], {'before': 'ac', 'after': 'battery'})
        self.assertEqual(json.loads((directory / 'raw.json').read_text())['power_observations'],
                         summary['power_observations'])
        timer.cancel.assert_called_once()
        timer.join.assert_called_once()

    def warmup(self, *args, **kwargs):
        return RequestResult(request_id=args[5], success=True, status_code=200, prompt_tokens=32,
                             output_tokens=64, ttft_s=0.05, e2e_s=0.1, text="warmup fixture")

    def test_case_records_warmups_and_measurement_options_without_network(self):
        process = Mock(pid=123)
        process.poll.return_value = None
        timer = Mock()
        directory = self.directory / "comparisons" / "case"
        def measured(config, **kwargs):
            self.assertEqual(config["num_requests"], 4)
            self.assertEqual(config["rate_rps"], 0.5)
            self.assertEqual(config["max_inflight"], 4)
            self.assertEqual(config["warmup_requests"], 0)
            self.assertTrue(config["ignore_eos"])
            self.assertFalse(kwargs["environment"]["cache_prompt"])
            for request_id in range(4):
                result = kwargs["request_fn"]("http://127.0.0.1:12345", "inference-model", "prompt", 64, 20, request_id, True)
                self.assertTrue(result.success)
            return self.artifact()
        with patch.object(CAMPAIGN.study, "capture_command", return_value=AC_POWER["power"]), \
                patch.object(CAMPAIGN.threading, "Timer", return_value=timer), \
                patch.object(CAMPAIGN, "request_completion", side_effect=self.warmup), \
                patch.object(CAMPAIGN.offered, "run_offered_load", side_effect=measured), \
                redirect_stdout(io.StringIO()):
            CAMPAIGN.run_case(process, 12345, directory, LOCK["profiles"][0], 0.5,
                              CONFIG, LOCK, CAMPAIGN.time.monotonic() + 90)
        prompts = json.loads((directory / "prompts.json").read_text())
        self.assertEqual(prompts["measured"], CAMPAIGN.prompt_sequence(CONFIG["prompts"], 4, 42))
        journal = [json.loads(line) for line in (directory / "requests.jsonl").read_text().splitlines()]
        self.assertEqual(sorted(row["request_id"] for row in journal), [-4, -3, -2, -1, 0, 1, 2, 3])
        self.assertTrue((directory / "raw.json").is_file())
        timer.cancel.assert_called_once()
        timer.join.assert_called_once()

    def test_case_transport_failure_keeps_partial_journal_and_cancels_watchdog(self):
        process = Mock(pid=123)
        process.poll.return_value = None
        timer = Mock()
        directory = self.directory / "partial-case"
        def fail_after_one(config, **kwargs):
            kwargs["request_fn"]("http://127.0.0.1:12345", "inference-model", "prompt", 64, 20, 0, True)
            raise TimeoutError("fixture request deadline")
        with patch.object(CAMPAIGN.study, "capture_command",
                          side_effect=[AC_POWER["power"], subprocess.TimeoutExpired('pmset', 10)]), \
                patch.object(CAMPAIGN.threading, "Timer", return_value=timer), \
                patch.object(CAMPAIGN, "request_completion", side_effect=self.warmup), \
                patch.object(CAMPAIGN.offered, "run_offered_load", side_effect=fail_after_one), \
                redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(TimeoutError, "request deadline"):
                CAMPAIGN.run_case(process, 12345, directory, LOCK["profiles"][0], 0.5,
                                  CONFIG, LOCK, CAMPAIGN.time.monotonic() + 90)
        self.assertEqual(len((directory / "requests.jsonl").read_text().splitlines()), 5)
        self.assertTrue((directory / "journal-state.json").exists())
        self.assertTrue((directory / "power-after.json").exists())
        self.assertEqual(json.loads((directory / 'power-after.json').read_text())['power_source'], 'unknown')
        timer.cancel.assert_called_once()
        timer.join.assert_called_once()

    def test_watchdog_stops_owned_server_and_cannot_turn_retained_raw_into_pass(self):
        process = Mock(pid=123)
        process.poll.return_value = None
        timer = Mock()
        def watchdog(interval, callback):
            self.assertLessEqual(interval, CONFIG["budgets_s"]["case"])
            timer.start.side_effect = callback
            return timer
        directory = self.directory / "expired"
        with patch.object(CAMPAIGN.study, "capture_command", return_value=AC_POWER["power"]), \
                patch.object(CAMPAIGN.threading, "Timer", side_effect=watchdog), \
                patch.object(CAMPAIGN, "stop_owned") as stop, \
                patch.object(CAMPAIGN, "request_completion", side_effect=self.warmup), \
                patch.object(CAMPAIGN.offered, "run_offered_load", return_value=self.artifact()), \
                redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex((RuntimeError, TimeoutError), "watchdog|budget"):
                CAMPAIGN.run_case(process, 12345, directory, LOCK["profiles"][0], 0.5,
                                  CONFIG, LOCK, CAMPAIGN.time.monotonic() + 90)
        stop.assert_called_once_with(process)
        timer.cancel.assert_called_once()
        timer.join.assert_called_once()

    def execute_fixture(self, result, failure_after=None):
        process = Mock(pid=123)
        calls, closed = [], []
        @contextmanager
        def server(cache, directory, profile, config, lock, deadline):
            try:
                yield process, 12345
            finally:
                closed.append(directory)
        def case(process, port, directory, profile, rate, config, lock, deadline):
            calls.append((profile["name"], rate))
            if failure_after is not None and len(calls) > failure_after:
                raise TimeoutError("fixture case budget")
            artifact = self.artifact(rate, profile)
            return {"arrival_summary": artifact["arrival_summary"],
                    "admitted_summary": artifact["admitted_summary"]}
        version = {"returncode": 0, "stdout": CONFIG["identities"]["runtime_commit"][:7], "stderr": ""}
        return calls, closed, server, case, version

    def test_complete_execution_on_battery_records_all_cells_and_closes_every_server(self):
        result = self.directory / "complete"
        result.mkdir()
        calls, closed, server, case, version = self.execute_fixture(result)
        with patch.object(CAMPAIGN.study, "check_day19_vm"), \
                patch.object(CAMPAIGN, "host_metadata", return_value={
                    'power': {'returncode': 0, 'stdout': "Now drawing from 'Battery Power'\n"}}), \
                patch.object(CAMPAIGN.study, "verify_cache", return_value=CONFIG["identities"]), \
                patch.object(CAMPAIGN.study, "capture_command", return_value=version), \
                patch.object(CAMPAIGN.study, "server", side_effect=server), \
                patch.object(CAMPAIGN, "run_case", side_effect=case), redirect_stdout(io.StringIO()):
            report = CAMPAIGN.execute(self.directory / "cache", result, CONFIG, LOCK)
        self.assertEqual(len(calls), 27)
        self.assertEqual(len(closed), 9)
        self.assertEqual(Counter(calls), Counter({(p["name"], r): 3 for p in LOCK["profiles"]
                                                 for r in CONFIG["rate_rps"]}))
        self.assertEqual(len(json.loads((result / "progress.json").read_text())), 27)
        self.assertIsInstance(report, dict)
        self.assertEqual(json.loads((result / 'host-before.json').read_text())['power_source'], 'battery')

    def test_failed_case_preserves_completed_progress_and_closes_current_server(self):
        result = self.directory / "partial-execute"
        result.mkdir()
        calls, closed, server, case, version = self.execute_fixture(result, failure_after=1)
        with patch.object(CAMPAIGN.study, "check_day19_vm"), \
                patch.object(CAMPAIGN, "host_metadata", return_value=copy.deepcopy(AC_POWER)), \
                patch.object(CAMPAIGN.study, "verify_cache", return_value=CONFIG["identities"]), \
                patch.object(CAMPAIGN.study, "capture_command", return_value=version), \
                patch.object(CAMPAIGN.study, "server", side_effect=server), \
                patch.object(CAMPAIGN, "run_case", side_effect=case), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(TimeoutError, "case budget"):
                CAMPAIGN.execute(self.directory / "cache", result, CONFIG, LOCK)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(closed), 1)
        self.assertEqual(len(json.loads((result / "progress.json").read_text())), 1)

    def test_main_exports_failure_with_checksums_and_releases_cache_lock(self):
        import fcntl

        cache = self.directory / "cache"
        cache.mkdir()
        for index, error in enumerate((TimeoutError("fixture case budget"), KeyboardInterrupt("cancelled"))):
            result = self.directory / f"main-partial-{index}"
            def interrupted(cache, resultdir, config, lock):
                (resultdir / "requests.jsonl").write_text('{"request_id":0,"success":true}\n')
                raise error
            with patch.object(CAMPAIGN.platform, "system", return_value="Darwin"), \
                    patch.object(CAMPAIGN.platform, "machine", return_value="arm64"), \
                    patch.object(CAMPAIGN, "find_cache", return_value=cache), \
                    patch.object(CAMPAIGN, "execute", side_effect=interrupted), \
                    patch.object(CAMPAIGN.signal, "setitimer"), redirect_stdout(io.StringIO()):
                self.assertEqual(CAMPAIGN.main(["run", "--results", str(result)]), 1)
            verification = json.loads((result / "verification.json").read_text())
            self.assertEqual(verification["status"], "fail")
            self.assertIn(type(error).__name__, verification["error"])
            with zipfile.ZipFile(result.with_suffix(".zip")) as archive:
                self.assertIsNone(archive.testzip())
                checksums = json.loads(archive.read(f"{result.name}/checksums.json"))
                self.assertIn("requests.jsonl", checksums)
                for path, digest in checksums.items():
                    self.assertEqual(hashlib.sha256(archive.read(f"{result.name}/{path}")).hexdigest(), digest)
            with (cache / ".lock").open("a") as guard:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(guard, fcntl.LOCK_UN)


if __name__ == "__main__":
    unittest.main()
