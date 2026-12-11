from __future__ import annotations

import contextlib
import copy
import csv
from dataclasses import asdict
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from inference_lab import study_report, study_slo
from inference_lab.metrics import RequestResult, summarize


EVIDENCE = Path(__file__).resolve().parents[1] / 'docs/evidence/day20-metal-study'
PROFILES = ('f16-serial', 'f16-batched', 'q4-batched')


def p95(values):
    ordered = sorted(values)
    index = (len(ordered) - 1) * .95
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def fixture():
    runs, requests = [], {}
    for profile in PROFILES:
        for concurrency in (1, 2, 4):
            for repeat in (1, 2, 3):
                artifact = f'comparisons/r{repeat}-{profile}-c{concurrency}/raw.json'
                request = asdict(RequestResult(
                    request_id=0, success=True, status_code=200,
                    prompt_tokens=10, output_tokens=64, ttft_s=.1, e2e_s=1,
                    tpot_s=.9 / 63, text='answer'))
                requests[artifact] = [request]
                runs.append({'profile': profile, 'concurrency': concurrency,
                             'repeat': repeat, 'artifact': artifact,
                             'summary': summarize([RequestResult(**request)], 64, 500, 5000)})
    return {'runs': runs, 'requests': requests, 'cells': [],
            'validation': {'status': 'pass', 'limits': [], 'counts': {},
                           'file_sha256': {}, 'provenance': {}}}


def set_case(model, profile, concurrency, rates=(1, 1, 1), ttfts=(.1, .1, .1),
             e2es=(1, 1, 1), failed_repeat=None):
    for run in model['runs']:
        if (run['profile'], run['concurrency']) != (profile, concurrency):
            continue
        index = run['repeat'] - 1
        request = model['requests'][run['artifact']][0]
        request.update(ttft_s=ttfts[index], e2e_s=e2es[index],
                       tpot_s=(e2es[index] - ttfts[index]) / 63)
        if run['repeat'] == failed_repeat:
            request.update(success=False, status_code=503, error='unavailable')
        run['summary'] = summarize([RequestResult(**request)], 64 / rates[index], 500, 5000)


def cell(analysis, profile, concurrency):
    return next(row for row in analysis['cells']
                if (row['profile'], row['concurrency']) == (profile, concurrency))


class StudySloTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.measured = study_report.validate_study(EVIDENCE)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def cli(self, *extra):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return study_slo.main([str(EVIDENCE), '--output-dir', str(self.root / 'cli'), *extra])
            except SystemExit as error:
                return error.code

    def test_saved_study_default_policy_selects_observed_q4_point(self):
        result = study_slo.analyze_study(self.measured)
        self.assertEqual(len(result['cells']), 9)
        self.assertEqual(sum(row['eligible'] for row in result['cells']), 7)
        winner = result['winner']
        self.assertEqual((winner['profile'], winner['concurrency']), ('q4-batched', 4))
        self.assertAlmostEqual(winner['output_tokens_per_second']['min'], 190.53052929151897)
        self.assertAlmostEqual(winner['output_tokens_per_second']['median'], 190.5772908782317)
        for measured_run in self.measured['runs']:
            row = cell(result, measured_run['profile'], measured_run['concurrency'])
            run = next(item for item in row['runs'] if item['repeat'] == measured_run['repeat'])
            requests = self.measured['requests'][measured_run['artifact']]
            expected_good = sum(item['success'] and item['ttft_s'] * 1000 <= 500
                                and item['e2e_s'] * 1000 <= 5000 for item in requests)
            self.assertEqual(run['good_requests'], expected_good)
            self.assertAlmostEqual(run['goodput_requests_per_second'],
                                   expected_good / measured_run['summary']['duration_s'])

    def test_tighter_policy_recomputes_request_goodput_and_changes_selection(self):
        result = study_slo.analyze_study(self.measured, ttft_ms=100, e2e_ms=1500)
        self.assertEqual(sum(row['eligible'] for row in result['cells']), 1)
        self.assertEqual((result['winner']['profile'], result['winner']['concurrency']),
                         ('q4-batched', 1))
        self.assertEqual([run['good_requests'] for run in cell(result, 'q4-batched', 2)['runs']],
                         [3, 2, 2])
        self.assertEqual([run['good_requests'] for run in cell(result, 'q4-batched', 4)['runs']],
                         [3, 3, 0])
        for measured_run in self.measured['runs']:
            reported = next(item for item in cell(result, measured_run['profile'],
                                                  measured_run['concurrency'])['runs']
                            if item['repeat'] == measured_run['repeat'])
            requests = self.measured['requests'][measured_run['artifact']]
            ttft = p95([item['ttft_s'] * 1000 for item in requests if item['success']])
            e2e = p95([item['e2e_s'] * 1000 for item in requests if item['success']])
            good = sum(item['success'] and item['ttft_s'] * 1000 <= 100
                       and item['e2e_s'] * 1000 <= 1500 for item in requests)
            self.assertAlmostEqual(reported['ttft_p95_ms'], ttft)
            self.assertAlmostEqual(reported['e2e_p95_ms'], e2e)
            self.assertEqual(reported['good_requests'], good)

    def test_a_single_bad_repetition_excludes_a_passing_median(self):
        model = fixture()
        set_case(model, 'q4-batched', 4, rates=(50, 50, 50), ttfts=(.1, .1, .501))
        result = study_slo.analyze_study(model)
        row = cell(result, 'q4-batched', 4)
        self.assertEqual(row['ttft_p95_ms']['median'], 100)
        self.assertFalse(row['eligible'])
        self.assertEqual([run['eligible'] for run in row['runs']], [True, True, False])
        self.assertNotEqual((result['winner']['profile'], result['winner']['concurrency']),
                            ('q4-batched', 4))

    def test_errors_exclude_an_otherwise_fast_profile(self):
        model = fixture()
        set_case(model, 'q4-batched', 4, rates=(100, 100, 100), failed_repeat=2)
        result = study_slo.analyze_study(model)
        rejected = cell(result, 'q4-batched', 4)
        self.assertFalse(rejected['eligible'])
        self.assertGreater(rejected['runs'][1]['error_rate'], 0)
        self.assertEqual(rejected['runs'][1]['good_requests'], 0)
        self.assertTrue(rejected['reasons'])

    def test_policy_boundaries_are_inclusive_for_runs_and_request_goodput(self):
        model = fixture()
        set_case(model, 'q4-batched', 4, ttfts=(.5, .5, .5), e2es=(5, 5, 5))
        boundary = cell(study_slo.analyze_study(model), 'q4-batched', 4)
        self.assertTrue(boundary['eligible'])
        self.assertEqual([row['good_requests'] for row in boundary['runs']], [1, 1, 1])
        set_case(model, 'q4-batched', 4, ttfts=(.500001, .5, .5), e2es=(5, 5.000001, 5))
        beyond = cell(study_slo.analyze_study(model), 'q4-batched', 4)
        self.assertFalse(beyond['eligible'])
        self.assertEqual([row['good_requests'] for row in beyond['runs']], [0, 0, 1])

    def test_selection_ranks_minimum_throughput_before_median(self):
        model = fixture()
        set_case(model, 'f16-batched', 4, rates=(10, 100, 100))
        set_case(model, 'q4-batched', 2, rates=(20, 30, 40))
        winner = study_slo.analyze_study(model)['winner']
        self.assertEqual((winner['profile'], winner['concurrency']), ('q4-batched', 2))
        self.assertEqual(winner['output_tokens_per_second']['min'], 20)

    def test_ranking_ties_use_median_then_profile_and_concurrency(self):
        model = fixture()
        set_case(model, 'f16-serial', 1, rates=(10, 20, 30))
        set_case(model, 'q4-batched', 4, rates=(10, 25, 30))
        winner = study_slo.analyze_study(model)['winner']
        self.assertEqual((winner['profile'], winner['concurrency']), ('q4-batched', 4))
        tied = study_slo.analyze_study(fixture())['winner']
        self.assertEqual((tied['profile'], tied['concurrency']), ('f16-batched', 1))

    def test_thresholds_require_positive_finite_numbers_and_reject_booleans(self):
        for name in ('ttft_ms', 'e2e_ms'):
            for invalid in (True, False, 0, -1, float('nan'), float('inf'), -float('inf'), '500', None):
                with self.subTest(name=name, invalid=invalid), self.assertRaises(ValueError):
                    study_slo.analyze_study(self.measured, **{name: invalid})

    def test_no_matching_cell_is_a_valid_analysis(self):
        result = study_slo.analyze_study(self.measured, ttft_ms=.0001, e2e_ms=.0001)
        self.assertIsNone(result['winner'])
        self.assertFalse(any(row['eligible'] for row in result['cells']))
        self.assertEqual(result['ranking'], [])
        self.assertEqual(len(result['cells']), 9)

    def test_outputs_are_deterministic_preserve_inputs_and_include_each_repeat(self):
        before = {path.name: path.read_bytes() for path in EVIDENCE.iterdir()}
        first, second = self.root / 'first', self.root / 'second'
        study_slo.write_analysis(EVIDENCE, first, ttft_ms=100, e2e_ms=1500)
        study_slo.write_analysis(EVIDENCE, second, ttft_ms=100, e2e_ms=1500)
        self.assertEqual({path.name for path in first.iterdir()},
                         {'analysis.json', 'results.csv', 'report.html'})
        for name in ('analysis.json', 'results.csv', 'report.html'):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes(), name)
        self.assertEqual({path.name: path.read_bytes() for path in EVIDENCE.iterdir()}, before)
        analysis = json.loads((first / 'analysis.json').read_text(encoding='utf-8'))
        self.assertEqual(sum(len(row['runs']) for row in analysis['cells']), 27)
        with (first / 'results.csv').open(newline='', encoding='utf-8') as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 9)
        self.assertEqual({(row['profile'], int(row['concurrency'])) for row in rows},
                         {(profile, concurrency) for profile in PROFILES for concurrency in (1, 2, 4)})
        for row in rows:
            self.assertEqual(float(row['ttft_limit_ms']), 100)
            self.assertEqual(float(row['e2e_limit_ms']), 1500)
            source = cell(analysis, row['profile'], int(row['concurrency']))
            for run in source['runs']:
                repeat = run['repeat']
                self.assertEqual(int(row[f'good_requests_repeat_{repeat}']), run['good_requests'])
                self.assertAlmostEqual(float(row[f'output_tokens_per_second_repeat_{repeat}']),
                                       run['output_tokens_per_second'])
        html = (first / 'report.html').read_text(encoding='utf-8').lower()
        self.assertIn('74%', html)
        self.assertIn('battery', html)
        self.assertNotIn('<script', html)
        self.assertNotIn('https://cdn.', html)

    def test_html_escapes_evidence_text(self):
        model = copy.deepcopy(self.measured)
        marker = '<script>alert("unsafe")</script>'
        model['validation']['provenance']['note'] = marker
        with patch.object(study_slo, 'validate_study', return_value=model):
            study_slo.write_analysis(EVIDENCE, self.root / 'escaped')
        html = (self.root / 'escaped/report.html').read_text(encoding='utf-8')
        self.assertNotIn(marker, html)
        self.assertIn('&lt;script&gt;', html)

    def test_corrupt_evidence_is_rejected_before_output_creation(self):
        copied = self.root / 'evidence'
        shutil.copytree(EVIDENCE, copied)
        path = copied / 'q4-batched.json'
        path.write_bytes(path.read_bytes() + b' ')
        output = self.root / 'invalid'
        with self.assertRaises(ValueError):
            study_slo.write_analysis(copied, output)
        self.assertFalse(output.exists())

    def test_existing_output_directory_is_never_overwritten(self):
        output = self.root / 'existing'
        output.mkdir()
        marker = output / 'keep.txt'
        marker.write_text('keep', encoding='utf-8')
        with self.assertRaises((ValueError, OSError)):
            study_slo.write_analysis(EVIDENCE, output)
        self.assertEqual(marker.read_text(encoding='utf-8'), 'keep')
        self.assertEqual(list(output.iterdir()), [marker])

    def test_cli_writes_a_successful_custom_policy_analysis(self):
        self.assertEqual(self.cli('--ttft-ms', '100', '--e2e-ms', '1500'), 0)
        result = json.loads((self.root / 'cli/analysis.json').read_text(encoding='utf-8'))
        self.assertEqual(result['policy']['ttft_ms'], 100)
        self.assertEqual(result['policy']['e2e_ms'], 1500)
        self.assertEqual(result['winner']['concurrency'], 1)

    def test_cli_rejects_invalid_thresholds_or_input_with_exit_two(self):
        for args in (('--ttft-ms', '0'), ('--e2e-ms', 'nan'), ('--ttft-ms', 'inf')):
            with self.subTest(args=args):
                self.assertEqual(self.cli(*args), 2)
                self.assertFalse((self.root / 'cli').exists())
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                code = study_slo.main([str(self.root / 'missing'), '--output-dir', str(self.root / 'cli')])
            except SystemExit as error:
                code = error.code
        self.assertEqual(code, 2)
        self.assertFalse((self.root / 'cli').exists())

    def test_cli_no_match_still_exports_results_and_exits_zero(self):
        self.assertEqual(self.cli('--ttft-ms', '.0001', '--e2e-ms', '.0001'), 0)
        result = json.loads((self.root / 'cli/analysis.json').read_text(encoding='utf-8'))
        self.assertIsNone(result['winner'])
        self.assertEqual(len(result['cells']), 9)


if __name__ == '__main__':
    unittest.main()
