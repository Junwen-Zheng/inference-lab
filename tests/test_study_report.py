from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from inference_lab import study_report


EVIDENCE = Path(__file__).resolve().parents[1] / "docs/evidence/day20-metal-study"
CASE = "comparisons/r1-f16-batched-c1"


class StudyReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.evidence = self.root / "evidence"
        shutil.copytree(EVIDENCE, self.evidence)

    def read(self, name):
        return json.loads((self.evidence / name).read_text(encoding="utf-8"))

    def write(self, name, value):
        path = self.evidence / name
        path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n",
                        encoding="utf-8")
        if name != "manifest.json":
            manifest = self.read("manifest.json")
            data = path.read_bytes()
            manifest["published"][name] = {
                "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            }
            self.write("manifest.json", manifest)

    def reject(self, filename, mutate):
        original = self.read(filename)
        changed = copy.deepcopy(original)
        mutate(changed)
        self.write(filename, changed)
        output = self.root / "invalid-report"
        try:
            with self.assertRaises(ValueError):
                study_report.write_report(self.evidence, output)
            self.assertFalse(output.exists())
        finally:
            self.write(filename, original)

    def change_request(self, bundle, field, value):
        raw = bundle["files"][f"{CASE}/raw.json"]["requests"][0]
        request_id = raw["request_id"]
        raw[field] = value
        journal = bundle["files"][f"{CASE}/requests.jsonl"]
        next(row for row in journal if row["request_id"] == request_id)[field] = value

    def mismatch(self, answer):
        bundle = self.read("answers.json")
        for path in ("answers/q4-batched/answers.json", "answers/q4-batched/answers.jsonl"):
            data = bundle["files"][path]
            rows = data["answers"] if isinstance(data, dict) else data
            rows[0]["request"]["text"] = answer
            rows[0]["exact_match"] = False
        bundle["files"]["answer-summary.json"]["q4-batched"]["exact_matches"] = 7
        self.write("answers.json", bundle)
        verification = self.read("verification.json")
        verification["evidence"]["paired_answers"]["q4-batched"]["exact_matches"] = 7
        self.write("verification.json", verification)

    def cli(self, output):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return study_report.main([str(self.evidence), "--output-dir", str(output)])
            except SystemExit as error:
                return error.code

    def test_published_evidence_reproduces_nine_cells_and_actual_counts(self):
        model = study_report.validate_study(self.evidence)
        self.assertEqual(len(model["runs"]), 27)
        self.assertEqual(len(model["cells"]), 9)
        self.assertEqual(len(model["answers"]), 8)
        self.assertEqual(model["validation"]["status"], "pass")
        counts = model["validation"]["counts"]
        self.assertEqual((counts["comparison_measured_requests"], counts["comparison_warmups"],
                          counts["pilot_cases"], counts["paired_answers"]), (324, 108, 6, 16))
        cells = {(row["profile"], row["concurrency"]): row for row in model["cells"]}
        for profile, throughput in (("f16-serial", 31.99), ("f16-batched", 99.25),
                                    ("q4-batched", 190.58)):
            self.assertAlmostEqual(cells[profile, 4]["metrics"]["output_tokens_per_second"]
                                   ["median"], throughput, places=2)
        self.assertEqual(sum(run["summary"]["attempted"] for run in model["runs"]), 324)

    def test_outputs_are_deterministic_and_inputs_remain_unchanged(self):
        before = {path.name: path.read_bytes() for path in self.evidence.iterdir()}
        first, second = self.root / "first", self.root / "second"
        study_report.write_report(self.evidence, first)
        study_report.write_report(self.evidence, second)
        self.assertEqual({path.name for path in first.iterdir()},
                         {"report.html", "results.csv", "validation.json", "charts.svg"})
        for name in ("report.html", "results.csv", "validation.json", "charts.svg"):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes(), name)
        self.assertEqual({path.name: path.read_bytes() for path in self.evidence.iterdir()}, before)
        with (first / "results.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 9)
        self.assertEqual({(row["profile"], int(row["concurrency"])) for row in rows},
                         {(profile, concurrency)
                          for profile in ("f16-serial", "f16-batched", "q4-batched")
                          for concurrency in (1, 2, 4)})
        self.assertIn("output_tokens_per_second_median", rows[0])
        self.assertIn("output_tokens_per_second_repeat_3", rows[0])
        html = (first / "report.html").read_text(encoding="utf-8")
        self.assertIn("74%", html)
        self.assertIn("battery", html.lower())
        self.assertIn("warmup", html.lower())
        self.assertIn("324", html)
        self.assertIn("108", html)

    def test_changed_bytes_are_rejected_before_output_creation(self):
        path = self.evidence / "f16-batched.json"
        path.write_bytes(path.read_bytes() + b" ")
        output = self.root / "tampered"
        with self.assertRaises(ValueError):
            study_report.write_report(self.evidence, output)
        self.assertFalse(output.exists())

    def test_missing_files_unsafe_manifest_paths_and_symlinks_are_rejected(self):
        manifest = self.read("manifest.json")
        changed = copy.deepcopy(manifest)
        changed["published"]["../outside.json"] = changed["published"].pop("README.md")
        self.write("manifest.json", changed)
        with self.assertRaises(ValueError):
            study_report.validate_study(self.evidence)
        self.write("manifest.json", manifest)
        for key, value in (("published_file", "../outside.json"),
                           ("entry", "../../raw.json")):
            changed = copy.deepcopy(manifest)
            changed["sources"][f"{CASE}/raw.json"][key] = value
            self.write("manifest.json", changed)
            with self.subTest(source_key=key), self.assertRaises(ValueError):
                study_report.validate_study(self.evidence)
        self.write("manifest.json", manifest)
        path = self.evidence / "README.md"
        saved = path.read_bytes()
        path.unlink()
        with self.assertRaises(ValueError):
            study_report.validate_study(self.evidence)
        target = self.root / "outside.md"
        target.write_bytes(saved)
        path.symlink_to(target)
        with self.assertRaises(ValueError):
            study_report.validate_study(self.evidence)

    def test_nonfinite_and_duplicate_json_keys_are_not_accepted_as_evidence(self):
        original = json.dumps(self.read("verification.json"))
        for text in ('{"status":"pass",' + original[1:],
                     original[:-1] + ',"unexpected":NaN}'):
            with self.subTest(text=text):
                path = self.evidence / "verification.json"
                path.write_text(text, encoding="utf-8")
                manifest = self.read("manifest.json")
                data = path.read_bytes()
                manifest["published"]["verification.json"] = {
                    "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                }
                self.write("manifest.json", manifest)
                with self.assertRaises(ValueError):
                    study_report.validate_study(self.evidence)

    def test_frozen_plan_requires_complete_unique_repeat_grid(self):
        for name, mutate in (
            ("missing", lambda rows: rows.pop()),
            ("duplicate", lambda rows: rows.__setitem__(1, copy.deepcopy(rows[0]))),
            ("boolean repeat", lambda rows: rows[0].update(repeat=True)),
        ):
            with self.subTest(name=name):
                self.reject("metadata.json",
                            lambda bundle: mutate(bundle["files"]["frozen-plan.json"]["order"]))

    def test_each_case_and_run_identity_must_be_present_once(self):
        self.reject("f16-batched.json",
                    lambda bundle: bundle["files"].pop(f"{CASE}/raw.json"))
        self.reject("f16-batched.json", lambda bundle: bundle["files"]
                    ["comparisons/r2-f16-batched-c1/raw.json"].update(
                        run_id=bundle["files"][f"{CASE}/raw.json"]["run_id"]))
        self.reject("metadata.json", lambda bundle: bundle["files"]["progress.json"][1]
                    .update(artifact=bundle["files"]["progress.json"][0]["artifact"]))

    def test_request_usage_ids_and_stream_measurements_are_validated(self):
        for field, value in (("output_tokens", True), ("output_tokens", 63),
                             ("prompt_tokens", -1), ("prompt_tokens", 58), ("request_id", 1),
                             ("ttft_s", True), ("ttft_s", -1), ("ttft_s", 10),
                             ("e2e_s", 0), ("tpot_s", 8),
                             ("chunk_gaps_s", [-0.1]), ("text", "")):
            with self.subTest(field=field, value=value):
                self.reject("f16-batched.json",
                            lambda bundle: self.change_request(bundle, field, value))

    def test_journal_and_warmups_must_match_the_raw_requests(self):
        self.reject("f16-batched.json", lambda bundle: bundle["files"]
                    [f"{CASE}/requests.jsonl"][-1].update(text="unrecorded answer"))
        self.reject("f16-batched.json", lambda bundle: bundle["files"]
                    [f"{CASE}/requests.jsonl"].append(copy.deepcopy(
                        bundle["files"][f"{CASE}/requests.jsonl"][-1])))
        self.reject("f16-batched.json", lambda bundle: bundle["files"]
                    [f"{CASE}/warmups.json"][0].update(request_id=0))

    def test_derived_metrics_are_checked_against_requests(self):
        for key, value in (("output_tokens_per_second", 1000), ("duration_s", -1),
                           ("attempted", True), ("successful", 11)):
            with self.subTest(key=key):
                self.reject("f16-batched.json", lambda bundle: bundle["files"]
                            [f"{CASE}/raw.json"]["summary"].update({key: value}))
        self.reject("f16-batched.json", lambda bundle: bundle["files"]
                    [f"{CASE}/raw.json"]["summary"]["ttft_ms"].update(p95=0))
        self.reject("summary.json", lambda rows: rows[0]["metrics"]
                    ["output_tokens_per_second"].update(median=1000))

    def test_workload_and_decoding_controls_cannot_drift_between_cases(self):
        for key, value in (("ignore_eos", False), ("max_tokens", 32),
                           ("seed", 0), ("concurrency", 4),
                           ("base_url", "http://example.invalid:1234"),
                           ("base_url", "http://127.0.0.1:1234"),
                           ("workload_sha256", "0" * 64)):
            with self.subTest(key=key):
                self.reject("f16-batched.json", lambda bundle: bundle["files"]
                            [f"{CASE}/raw.json"]["config"].update({key: value}))
        self.reject("f16-batched.json", lambda bundle: bundle["files"]
                    [f"{CASE}/prompts.json"]["measured"][0].update(prompt="different prompt"))

    def test_runtime_model_identity_slots_and_context_must_agree(self):
        for key, value in (("model_sha256", "0" * 64), ("runtime_commit", "0" * 40),
                           ("model_revision", "0" * 40), ("profile", "q4-batched"),
                           ("slots", 1), ("context_per_slot", 1024),
                           ("cache_prompt", True), ("sampler_seed", 0)):
            with self.subTest(key=key):
                self.reject("f16-batched.json", lambda bundle: bundle["files"]
                            [f"{CASE}/raw.json"]["environment"].update({key: value}))

    def test_backend_observations_commands_and_cleanup_are_checked(self):
        prefix = "servers/r1-f16-batched"
        for filename, key, value in (("observation.json", "offloaded_layers", 0),
                                     ("observation.json", "total_slots", 1),
                                     ("props.json", "total_slots", 1),
                                     ("cleanup.json", "owned_server_stopped", False)):
            with self.subTest(filename=filename, key=key):
                self.reject("servers.json", lambda bundle: bundle["files"]
                            [f"{prefix}/{filename}"].update({key: value}))
        def changed_context(bundle):
            command = bundle["files"][f"{prefix}/command.json"]
            command[command.index("--ctx-size") + 1] = "4096"
        self.reject("servers.json", changed_context)

    def test_pilot_and_verification_counts_cannot_claim_missing_work(self):
        self.reject("pilot.json", lambda bundle: bundle["files"]["pilot.json"].pop())
        for key, value in (("comparison_measured_requests", 323),
                           ("comparison_warmups", 107), ("comparison_cases", 26),
                           ("repetitions", True)):
            with self.subTest(key=key):
                self.reject("verification.json", lambda artifact: artifact["evidence"]
                            .update({key: value}))

    def test_answer_flags_are_derived_from_the_recorded_text(self):
        for key, value in (("exact_match", False), ("hit_token_ceiling", True)):
            with self.subTest(key=key):
                self.reject("answers.json", lambda bundle: bundle["files"]
                            ["answers/q4-batched/answers.json"]["answers"][0]
                            .update({key: value}))
        self.reject("answers.json", lambda bundle: bundle["files"]
                    ["answers/q4-batched/answers.jsonl"][0]["request"].update(text="wrong"))

    def test_answer_mismatches_are_results_and_html_escapes_recorded_text(self):
        attack = '<script>alert("external")</script><img src="https://example.test/a">'
        self.mismatch(attack)
        model = study_report.write_report(self.evidence, self.root / "escaped")
        self.assertEqual(len(model["answers"]), 8)
        html = (self.root / "escaped/report.html").read_text(encoding="utf-8")
        self.assertIn("&lt;script&gt;", html)
        self.assertNotIn(attack, html)
        self.assertNotIn('<script', html.lower())
        self.assertNotIn('<img', html.lower())
        self.assertNotIn('src="https://', html.lower())
        self.assertNotIn('<iframe', html.lower())
        self.assertNotIn('<link', html.lower())

    def test_existing_output_and_symlinks_are_never_overwritten(self):
        populated, empty, link = [self.root / name for name in ("populated", "empty", "link")]
        populated.mkdir()
        empty.mkdir()
        marker = populated / "report.html"
        marker.write_text("keep this report", encoding="utf-8")
        target = self.root / "missing-target"
        link.symlink_to(target, target_is_directory=True)
        for output in (populated, empty, link, self.evidence):
            with self.subTest(output=output):
                self.assertEqual(self.cli(output), 2)
        self.assertEqual(marker.read_text(encoding="utf-8"), "keep this report")
        self.assertEqual(list(empty.iterdir()), [])
        self.assertTrue(link.is_symlink())
        self.assertFalse(target.exists())

    def test_cli_returns_failure_without_partial_report_on_invalid_input(self):
        (self.evidence / "summary.json").write_text("broken", encoding="utf-8")
        output = self.root / "cli-invalid"
        self.assertEqual(self.cli(output), 2)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
