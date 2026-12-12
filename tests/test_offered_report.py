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
from statistics import median
from unittest.mock import patch

from inference_lab import offered_report


EVIDENCE = Path(__file__).resolve().parents[1] / "docs/evidence/day25-metal-offered"
CASE = "comparisons/r1-f16-batched-rps1"


class OfferedReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.evidence = self.root / "evidence"
        shutil.copytree(EVIDENCE, self.evidence)

    def read(self, name):
        return json.loads((self.evidence / name).read_text(encoding="utf-8"))

    def seal(self, name, sources=True):
        manifest = self.read("manifest.json")
        data = (self.evidence / name).read_bytes()
        manifest["published"][name] = {
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        }
        if sources and name.endswith(".json"):
            bundle = json.loads(data)
            for record in manifest["sources"].values():
                if record["published_file"] != name:
                    continue
                content = bundle if record["entry"] is None else bundle["files"].get(record["entry"])
                if content is None:
                    continue
                if record["format"] == "jsonl":
                    text = "".join(json.dumps(row, allow_nan=False) + "\n" for row in content)
                else:
                    text = json.dumps(content, indent=2, allow_nan=False) + "\n"
                record["redacted_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        (self.evidence / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def write(self, name, value):
        (self.evidence / name).write_text(
            json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        if name != "manifest.json":
            self.seal(name)

    def reject(self, filename, mutate):
        original = self.read(filename)
        changed = copy.deepcopy(original)
        mutate(changed)
        self.write(filename, changed)
        output = self.root / "invalid-report"
        try:
            with self.assertRaises(ValueError):
                offered_report.write_report(self.evidence, output)
            self.assertFalse(output.exists())
        finally:
            self.write(filename, original)

    def change_result(self, bundle, field, value):
        raw = bundle["files"][f"{CASE}/raw.json"]["arrivals"][0]["result"]
        raw[field] = value
        journal = bundle["files"][f"{CASE}/requests.jsonl"]
        next(row for row in journal if row["request_id"] == 0)[field] = value

    def cli(self, output):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return offered_report.main([str(self.evidence), "--output-dir", str(output)])
            except SystemExit as error:
                return error.code

    def test_saved_study_has_complete_grid_and_actual_arrival_counts(self):
        model = offered_report.validate_study(self.evidence)
        self.assertEqual((len(model["runs"]), len(model["cells"])), (27, 9))
        counts = model["validation"]["counts"]
        self.assertEqual(model["validation"]["status"], "pass")
        for key, value in {"comparison_cases": 27, "scheduled_arrivals": 252,
                           "successful_completions": 209, "client_inflight_rejections": 43,
                           "request_failures": 0, "scheduler_misses": 0, "warmups": 108,
                           "server_sessions": 9, "source_artifacts": 311}.items():
            self.assertEqual(counts[key], value, key)
        self.assertEqual({(row["profile"], row["rate_rps"]) for row in model["cells"]},
                         {(profile, rate) for profile in
                          ("f16-serial", "f16-batched", "q4-batched") for rate in (0.5, 1, 2)})
        for run in model["runs"]:
            summary = run["arrival_summary"]
            self.assertEqual(summary["scheduled"], sum(summary[key] for key in
                             ("successful", "failed", "client_inflight_rejected", "scheduler_missed")))
        run = next(row for row in model["runs"] if row["profile"] == "f16-serial"
                   and row["repeat"] == 1 and row["rate_rps"] == 2)
        self.assertEqual((run["arrival_summary"]["successful"],
                          run["arrival_summary"]["client_inflight_rejected"]), (7, 9))
        raw = self.read("f16-serial.json")["files"][run["artifact"]]
        latencies = sorted(row["arrival_e2e_s"] * 1000 for row in raw["arrivals"]
                           if row["outcome"] == "successful")
        position = (len(latencies) - 1) * 0.95
        low = int(position)
        expected = latencies[low] + (latencies[low + 1] - latencies[low]) * (position - low)
        self.assertAlmostEqual(run["arrival_summary"]["arrival_e2e_ms"]["p95"], expected)
        duration = 8 + run["arrival_summary"]["drain_s"]
        self.assertGreater(duration, 14)
        self.assertAlmostEqual(run["admitted_summary"]["output_tokens_per_second"], 7 * 64 / duration)
        self.assertAlmostEqual(run["arrival_summary"]["admitted_requests_per_second"], 7 / 8)
        for cell in model["cells"]:
            runs = sorted((row for row in model["runs"] if row["profile"] == cell["profile"]
                           and row["rate_rps"] == cell["rate_rps"]), key=lambda row: row["repeat"])
            values = [row["arrival_summary"]["arrival_e2e_ms"]["p95"] for row in runs]
            actual = cell["metrics"]["arrival_e2e_p95_ms"]
            self.assertEqual(actual, {"values": values, "median": median(values),
                                      "min": min(values), "max": max(values)})

    def test_report_is_deterministic_offline_and_leaves_evidence_unchanged(self):
        before = {path.name: path.read_bytes() for path in self.evidence.iterdir()}
        first, second = self.root / "first", self.root / "second"
        with patch("socket.socket", side_effect=AssertionError("Report attempted network I/O")):
            offered_report.write_report(self.evidence, first)
            offered_report.write_report(self.evidence, second)
        names = {"report.html", "charts.svg", "results.csv", "validation.json"}
        self.assertEqual({path.name for path in first.iterdir()}, names)
        for name in names:
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes(), name)
        self.assertEqual({path.name: path.read_bytes() for path in self.evidence.iterdir()}, before)
        with (first / "results.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 27)
        self.assertEqual({float(row["offered_rps"]) for row in rows}, {0.5, 1, 2})

    def test_public_hash_or_size_mismatch_stops_before_creating_output(self):
        path = self.evidence / "f16-batched.json"
        path.write_bytes(path.read_bytes() + b" ")
        output = self.root / "invalid"
        with self.assertRaises(ValueError):
            offered_report.write_report(self.evidence, output)
        self.assertFalse(output.exists())

    def test_manifest_paths_missing_sources_and_symlinks_are_rejected(self):
        self.reject("manifest.json", lambda value: value["published"].update(
            {"../outside.json": value["published"].pop("README.md")}))
        for key, value in (("published_file", "../outside.json"), ("entry", "../../raw.json")):
            with self.subTest(key=key):
                self.reject("manifest.json", lambda manifest: manifest["sources"]
                            [f"{CASE}/raw.json"].update({key: value}))
        path = self.evidence / "README.md"
        saved = path.read_bytes()
        path.unlink()
        with self.assertRaises(ValueError):
            offered_report.validate_study(self.evidence)
        target = self.root / "outside.md"
        target.write_bytes(saved)
        path.symlink_to(target)
        with self.assertRaises(ValueError):
            offered_report.validate_study(self.evidence)

    def test_duplicate_json_keys_and_nonfinite_numbers_are_rejected_after_resealing(self):
        original = json.dumps(self.read("verification.json"))
        for text in ('{"status":"pass",' + original[1:],
                     original[:-1] + ',"unexpected":NaN}',
                     original[:-1] + ',"unexpected":1e999}'):
            with self.subTest(text=text):
                (self.evidence / "verification.json").write_text(text, encoding="utf-8")
                self.seal("verification.json", sources=False)
                with self.assertRaises(ValueError):
                    offered_report.validate_study(self.evidence)

    def test_frozen_plan_requires_unique_complete_grid_and_fixed_controls(self):
        for mutate in (lambda rows: rows.pop(),
                       lambda rows: rows.__setitem__(1, copy.deepcopy(rows[0])),
                       lambda rows: rows[0].update(repeat=True)):
            self.reject("metadata.json", lambda bundle: mutate(
                bundle["files"]["frozen-plan.json"]["order"]))
        self.reject("metadata.json", lambda bundle: bundle["files"]["frozen-plan.json"]
                    .update(window_s=16))

    def test_case_raw_identity_and_progress_must_account_for_each_run_once(self):
        self.reject("f16-batched.json", lambda bundle: bundle["files"].pop(f"{CASE}/raw.json"))
        self.reject("f16-batched.json", lambda bundle: bundle["files"]
                    ["comparisons/r2-f16-batched-rps1/raw.json"].update(
                        run_id=bundle["files"][f"{CASE}/raw.json"]["run_id"]))
        self.reject("metadata.json", lambda bundle: bundle["files"]["progress.json"][1]
                    .update(artifact=bundle["files"]["progress.json"][0]["artifact"]))

    def test_response_journal_warmups_and_watchdog_are_cross_checked(self):
        self.reject("f16-batched.json", lambda bundle: bundle["files"]
                    [f"{CASE}/requests.jsonl"][-1].update(text="unrecorded answer"))
        self.reject("f16-batched.json", lambda bundle: bundle["files"]
                    [f"{CASE}/requests.jsonl"].append(copy.deepcopy(
                        bundle["files"][f"{CASE}/requests.jsonl"][-1])))
        self.reject("f16-batched.json", lambda bundle: bundle["files"]
                    [f"{CASE}/warmups.json"][0].update(request_id=0))
        self.reject("f16-batched.json", lambda bundle: bundle["files"]
                    [f"{CASE}/journal-state.json"].update(watchdog_expired=True))

    def test_schedule_and_recorded_latency_are_independently_recomputed(self):
        for key, value in (("scheduled_offset_s", 0.5), ("decision_lateness_s", 1),
                           ("worker_started_offset_s", -1), ("completed_offset_s", 0),
                           ("arrival_e2e_s", 0), ("outcome", "client_inflight_rejected")):
            with self.subTest(key=key):
                self.reject("f16-batched.json", lambda bundle: bundle["files"]
                            [f"{CASE}/raw.json"]["arrivals"][0].update({key: value}))
        self.reject("f16-batched.json", lambda bundle: bundle["files"]
                    [f"{CASE}/raw.json"]["arrivals"].pop())

    def test_usage_stream_timings_and_prompt_token_identity_are_not_trusted(self):
        for key, value in (("output_tokens", True), ("output_tokens", 63),
                           ("prompt_tokens", -1), ("prompt_tokens", 1),
                           ("ttft_s", -1), ("ttft_s", 20), ("tpot_s", 8),
                           ("chunk_gaps_s", [-0.1]), ("text", "")):
            with self.subTest(key=key, value=value):
                self.reject("f16-batched.json",
                            lambda bundle: self.change_result(bundle, key, value))

    def test_forged_summaries_are_rejected_even_when_all_summary_copies_agree(self):
        originals = {name: self.read(name) for name in
                     ("f16-batched.json", "metadata.json", "summary.json")}
        artifact = f"{CASE}/raw.json"
        for section, key, value in (("arrival_summary", "scheduled", 7),
                                    ("arrival_summary", "client_inflight_rejected", 1),
                                    ("arrival_summary", "drain_s", 99),
                                    ("admitted_summary", "output_tokens_per_second", 1000)):
            with self.subTest(section=section, key=key):
                changed = copy.deepcopy(originals)
                changed["f16-batched.json"]["files"][artifact][section][key] = value
                for rows in (changed["metadata.json"]["files"]["progress.json"],
                             changed["summary.json"]):
                    next(row for row in rows if row["artifact"] == artifact)[section][key] = value
                for name, data in changed.items():
                    self.write(name, data)
                with self.assertRaises(ValueError):
                    offered_report.validate_study(self.evidence)
                for name, data in originals.items():
                    self.write(name, data)
        self.reject("verification.json", lambda value: value["evidence"]
                    .update(scheduled_arrivals=251))

    def test_prompts_decoding_and_workload_cannot_drift(self):
        for key, value in (("ignore_eos", False), ("max_tokens", 32), ("seed", 0),
                           ("max_inflight", 8), ("rate_rps", 2.0),
                           ("base_url", "http://example.invalid:1234"),
                           ("workload_sha256", "0" * 64)):
            with self.subTest(key=key):
                self.reject("f16-batched.json", lambda bundle: bundle["files"]
                            [f"{CASE}/raw.json"]["config"].update({key: value}))
        self.reject("f16-batched.json", lambda bundle: bundle["files"]
                    [f"{CASE}/prompts.json"]["measured"][0].update(prompt="different prompt"))

    def test_power_model_backend_and_owned_cleanup_must_match_saved_observations(self):
        self.reject("f16-batched.json", lambda bundle: bundle["files"]
                    [f"{CASE}/power-before.json"].update(power_source="ac"))
        for key, value in (("model_sha256", "0" * 64), ("runtime_commit", "0" * 40),
                           ("slots", 1), ("cache_prompt", True)):
            with self.subTest(key=key):
                self.reject("f16-batched.json", lambda bundle: bundle["files"]
                            [f"{CASE}/raw.json"]["environment"].update({key: value}))
        for filename, key, value in (("observation", "offloaded_layers", 0),
                                     ("cleanup", "owned_server_stopped", False)):
            with self.subTest(filename=filename):
                self.reject("servers.json", lambda bundle: bundle["files"]
                            [f"servers/r1-f16-batched/runtime/{filename}.json"].update({key: value}))

    def test_source_csv_requires_exact_columns_unique_rows_and_matching_values(self):
        path = self.evidence / "results.csv"
        original = path.read_text(encoding="utf-8")
        rows = list(csv.reader(io.StringIO(original)))
        corruptions = [rows[:-1], rows + [rows[1]],
                       [["unexpected", *rows[0][1:]], *rows[1:]],
                       [rows[0], [*rows[1][:-1], "-1"], *rows[2:]]]
        for rows in corruptions:
            with self.subTest(rows=rows[:2]):
                data = io.StringIO(newline="")
                csv.writer(data).writerows(rows)
                path.write_text(data.getvalue(), encoding="utf-8")
                self.seal("results.csv")
                with self.assertRaises(ValueError):
                    offered_report.validate_study(self.evidence)

    def test_report_labels_explain_conditional_latency_drops_and_battery_limits(self):
        model = offered_report.validate_study(self.evidence)
        html = offered_report.render_html(model)
        for phrase in ("successful", "client", "reject", "failure", "battery", "79%", "74%",
                       "warmup", "252", "209", "43"):
            self.assertIn(phrase.lower(), html.lower())
        attack = '<script>alert("external")</script><img src="https://example.test/a">'
        changed = copy.deepcopy(model)
        original_profile = offered_report.PROFILES[0]
        for cell in changed["cells"]:
            if cell["profile"] == original_profile:
                cell["profile"] = attack
        with patch.object(offered_report, "PROFILES", (attack, *offered_report.PROFILES[1:])):
            for output in (offered_report.render_html(changed),
                           offered_report.render_charts(changed["cells"])):
                self.assertNotIn(attack, output)
                self.assertIn("&lt;script&gt;", output)
                self.assertNotIn("<script", output.lower())
                self.assertNotIn('<img', output.lower())

    def test_cli_accepts_only_fresh_outputs_and_bad_input_creates_no_report(self):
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
        self.assertFalse(target.exists())
        self.assertTrue(link.is_symlink())
        self.assertEqual(self.cli(self.root / "valid-cli"), 0)
        (self.evidence / "summary.json").write_text("broken", encoding="utf-8")
        output = self.root / "cli-invalid"
        self.assertEqual(self.cli(output), 2)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
