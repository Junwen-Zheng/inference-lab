from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
import tempfile

from .offered_report import write_report as write_offered_report
from .study_report import StudyError, write_report
from .study_slo import write_analysis

EVIDENCE_DIR = Path('docs/evidence/day20-metal-study')
REPORT_DIR = Path('docs/reports/metal-study')
OFFERED_EVIDENCE_DIR = Path('docs/evidence/day25-metal-offered')
OFFERED_REPORT_DIR = Path('docs/reports/metal-offered')
STUDY_FILES = ('report.html', 'charts.svg', 'results.csv', 'validation.json')
SLO_FILES = ('analysis.json', 'report.html', 'results.csv')
REPORT_FILES = tuple((REPORT_DIR / name).as_posix() for name in STUDY_FILES) + tuple(
    (REPORT_DIR / 'slo' / policy / name).as_posix()
    for policy in ('default', 'tight') for name in SLO_FILES
) + tuple((OFFERED_REPORT_DIR / name).as_posix() for name in STUDY_FILES)


def _committed_file(root, relative):
    path = root
    for part in Path(relative).parts:
        path /= part
        if path.is_symlink():
            raise StudyError(f'{relative}: symlinks are not allowed ({path.relative_to(root).as_posix()})')
    if not path.is_file():
        raise StudyError(f'{relative}: missing or not a regular file')
    return path


def check_reports(root: Path):
    root = Path(root).resolve()
    if not root.is_dir():
        raise StudyError('.: checkout root is not a directory')
    committed = {relative: _committed_file(root, relative) for relative in REPORT_FILES}
    temp_root = Path(tempfile.gettempdir()).resolve()
    if temp_root.is_relative_to(root):
        raise StudyError('Temporary directory must be outside the checkout')

    files = []
    with tempfile.TemporaryDirectory(prefix='inference-lab-report-check-', dir=temp_root) as directory:
        temporary = Path(directory)
        evidence = root / EVIDENCE_DIR
        try:
            write_report(evidence, temporary / 'study')
            write_analysis(evidence, temporary / 'default', 500.0, 5000.0)
            write_analysis(evidence, temporary / 'tight', 100.0, 1500.0)
        except (ValueError, OSError, KeyError, TypeError) as error:
            raise StudyError(f'{EVIDENCE_DIR.as_posix()}: {error}') from error

        try:
            write_offered_report(root / OFFERED_EVIDENCE_DIR, temporary / 'offered')
        except (ValueError, OSError, KeyError, TypeError) as error:
            raise StudyError(f'{OFFERED_EVIDENCE_DIR.as_posix()}: {error}') from error

        expected = {REPORT_DIR / name: temporary / 'study' / name for name in STUDY_FILES}
        expected.update({
            REPORT_DIR / 'slo' / policy / name: temporary / policy / name
            for policy in ('default', 'tight') for name in SLO_FILES
        })
        expected.update({OFFERED_REPORT_DIR / name: temporary / 'offered' / name for name in STUDY_FILES})
        for relative, generated in expected.items():
            label = relative.as_posix()
            try:
                data = committed[label].read_bytes()
                if data != generated.read_bytes():
                    raise StudyError(f'{label}: differs from regenerated report')
            except OSError as error:
                raise StudyError(f'{label}: cannot read report: {error.strerror or error}') from error
            files.append({'path': label, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)})
    return {'status': 'pass', 'files': files}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Check committed reports against verified study evidence.')
    parser.add_argument('--root', type=Path, default=Path.cwd(), help='Repository checkout (default: current directory)')
    args = parser.parse_args(argv)
    try:
        result = check_reports(args.root)
    except (StudyError, OSError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 2
    print(f"PASS: {len(result['files'])} committed report files match verified evidence")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
