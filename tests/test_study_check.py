from __future__ import annotations

import contextlib
import hashlib
import io
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from inference_lab import study_check


SOURCE = Path(__file__).resolve().parents[1]
EVIDENCE = Path('docs/evidence/day20-metal-study')
REPORT = Path('docs/reports/metal-study')
EXPECTED = tuple(sorted(
    [str(REPORT / name) for name in
     ('report.html', 'charts.svg', 'results.csv', 'validation.json')]
    + [str(REPORT / 'slo' / policy / name)
       for policy in ('default', 'tight')
       for name in ('analysis.json', 'report.html', 'results.csv')]
))


def contents(root):
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob('*') if path.is_file()}


class StudyCheckTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / 'checkout'
        for relative in (EVIDENCE, REPORT):
            shutil.copytree(SOURCE / relative, self.root / relative)

    def cli(self, arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = study_check.main(arguments)
            except SystemExit as error:
                code = error.code
        return code, stdout.getvalue(), stderr.getvalue()

    def rejects(self, relative):
        with self.assertRaises(ValueError) as error:
            study_check.check_reports(self.root)
        self.assertIn(str(relative), str(error.exception))

    def test_committed_reports_match_verified_evidence_and_report_real_hashes(self):
        result = study_check.check_reports(SOURCE)
        self.assertEqual(result['status'], 'pass')
        rows = result['files']
        self.assertEqual(sorted(row['path'] for row in rows), list(EXPECTED))
        self.assertEqual(len(rows), 10)
        for row in rows:
            with self.subTest(path=row['path']):
                data = (SOURCE / row['path']).read_bytes()
                self.assertEqual(row['bytes'], len(data))
                self.assertEqual(row['sha256'], hashlib.sha256(data).hexdigest())

    def test_check_preserves_every_fixture_file_and_creates_no_repository_outputs(self):
        before = contents(self.root)
        result = study_check.check_reports(self.root)
        self.assertEqual(result['status'], 'pass')
        self.assertEqual(contents(self.root), before)
        self.assertEqual(sorted(path.name for path in self.root.iterdir()), ['docs'])

    def test_byte_drift_in_each_of_ten_report_files_is_rejected(self):
        for relative in EXPECTED:
            path = self.root / relative
            original = path.read_bytes()
            path.write_bytes(original + b'\n')
            try:
                with self.subTest(path=relative):
                    self.rejects(relative)
            finally:
                path.write_bytes(original)

    def test_missing_report_is_rejected_without_recreating_it(self):
        relative = REPORT / 'charts.svg'
        path = self.root / relative
        path.unlink()
        before = contents(self.root)
        self.rejects(relative)
        self.assertFalse(path.exists())
        self.assertEqual(contents(self.root), before)

    def test_directory_in_place_of_report_is_rejected(self):
        relative = REPORT / 'results.csv'
        path = self.root / relative
        path.unlink()
        path.mkdir()
        self.rejects(relative)
        self.assertTrue(path.is_dir())
        self.assertEqual(list(path.iterdir()), [])

    def test_identical_report_reached_through_symlink_is_rejected(self):
        relative = REPORT / 'validation.json'
        path = self.root / relative
        target = self.root.parent / 'validation.json'
        original = path.read_bytes()
        target.write_bytes(original)
        path.unlink()
        path.symlink_to(target)
        self.rejects(relative)
        self.assertTrue(path.is_symlink())
        self.assertEqual(target.read_bytes(), original)

    def test_symlink_ancestors_cannot_redirect_committed_report_paths(self):
        for relative in (Path('docs'), Path('docs/reports'), REPORT,
                         REPORT / 'slo', REPORT / 'slo/default'):
            path = self.root / relative
            target = path.with_name(path.name + '-target')
            path.rename(target)
            path.symlink_to(target, target_is_directory=True)
            try:
                with self.subTest(parent=relative):
                    self.rejects(relative)
            finally:
                path.unlink()
                target.rename(path)

    def test_saved_slo_policies_cannot_be_swapped(self):
        source = self.root / REPORT / 'slo/tight/analysis.json'
        relative = REPORT / 'slo/default/analysis.json'
        (self.root / relative).write_bytes(source.read_bytes())
        self.rejects(relative)

    def test_corrupt_source_evidence_is_rejected_and_never_rewritten(self):
        path = self.root / EVIDENCE / 'f16-batched.json'
        path.write_bytes(path.read_bytes() + b' ')
        before = contents(self.root)
        with self.assertRaises(ValueError):
            study_check.check_reports(self.root)
        self.assertEqual(contents(self.root), before)

    def test_readmes_and_unrelated_documentation_are_outside_generated_file_scope(self):
        for relative in (REPORT / 'README.md', REPORT / 'slo/README.md',
                         Path('docs/notes.md')):
            (self.root / relative).write_text('Handwritten notes.\n', encoding='utf-8')
        before = contents(self.root)
        result = study_check.check_reports(self.root)
        self.assertEqual(sorted(row['path'] for row in result['files']), list(EXPECTED))
        self.assertEqual(contents(self.root), before)

    def test_cli_supports_explicit_root_and_reports_drift_with_relative_path(self):
        old_cwd = Path.cwd()
        os.chdir(self.root.parent)
        try:
            code, stdout, stderr = self.cli(['--root', str(self.root)])
            self.assertEqual(code, 0)
            self.assertIn('PASS', stdout)
            self.assertIn('10', stdout)
            self.assertEqual(stderr, '')
            relative = REPORT / 'slo/tight/results.csv'
            path = self.root / relative
            path.write_bytes(path.read_bytes() + b'\n')
            code, stdout, stderr = self.cli(['--root', str(self.root)])
            self.assertEqual(code, 2)
            self.assertIn('FAIL', stderr)
            self.assertIn(str(relative), stderr)
            self.assertNotIn('Traceback', stderr)
        finally:
            os.chdir(old_cwd)

    def test_temporary_outputs_are_removed_on_success_and_report_mismatch(self):
        temporary = self.root.parent / 'temporary'
        temporary.mkdir()
        with patch('tempfile.tempdir', str(temporary)):
            study_check.check_reports(self.root)
            self.assertEqual(list(temporary.iterdir()), [])
            path = self.root / REPORT / 'report.html'
            path.write_bytes(path.read_bytes() + b'\n')
            with self.assertRaises(ValueError):
                study_check.check_reports(self.root)
            self.assertEqual(list(temporary.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
