from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from html import escape
import io
import json
import math
from pathlib import Path
from statistics import median
import sys

from .metrics import RequestResult, summarize
from .study_report import StudyError, validate_study

METRICS = ('output_tokens_per_second', 'ttft_p95_ms', 'e2e_p95_ms',
           'goodput_requests_per_second')
LIMITS = [
    'An observed operating point describes these saved runs, not production capacity or a guarantee.',
    'Each cell contains three closed-loop runs of 12 measured requests and four excluded warmups; outputs are fixed at 64 tokens.',
    'The Apple M4 / 16 GB host started on battery at 74%; power and thermals were not controlled.',
    'Run-level p95 gates and per-request goodput answer different questions. All three runs must pass the p95 gates with zero errors.',
    'Throughput and goodput use recorded wall-clock duration, including client scheduling and synchronous journal writes.',
    'Observed min/max are repetition ranges, not confidence intervals. Profiles change batching, slot count and total context together.',
    'Unsigned evidence hashes establish integrity, not independent authenticity. Eight paired toy answers do not establish general quality parity.',
    'Native Apple Metal and GGUF Q4_K_M results do not validate NVIDIA/vLLM, AWQ or GPU Kubernetes.',
]


def _limit(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be a finite positive number')
    return float(value)


def _spread(values):
    return {'values': values, 'min': min(values), 'median': median(values), 'max': max(values)}


def analyze_study(model, ttft_ms=500.0, e2e_ms=5000.0):
    ttft_ms, e2e_ms = _limit(ttft_ms, 'TTFT limit'), _limit(e2e_ms, 'E2E limit')
    if model['validation']['status'] != 'pass':
        raise ValueError('Study validation must pass before analysis')
    groups = {}
    for run in model['runs']:
        requests = model['requests'][run['artifact']]
        summary = summarize([RequestResult(**request) for request in requests],
                            run['summary']['duration_s'], ttft_ms, e2e_ms)
        if not requests:
            raise ValueError('A measured run cannot be empty')
        ttft, e2e = summary['ttft_ms']['p95'], summary['e2e_ms']['p95']
        reasons = []
        if ttft is None or ttft > ttft_ms:
            reasons.append('TTFT p95 exceeds limit or is missing')
        if e2e is None or e2e > e2e_ms:
            reasons.append('E2E p95 exceeds limit or is missing')
        if summary['error_rate'] != 0:
            reasons.append('Request errors')
        throughput = summary['output_tokens_per_second']
        if throughput is None:
            raise ValueError('Measured output token counts are required')
        good = summary['slo']['good_requests']
        item = {'repeat': run['repeat'], 'artifact': run['artifact'], 'eligible': not reasons,
                'reasons': reasons, 'ttft_p95_ms': ttft, 'e2e_p95_ms': e2e,
                'error_rate': summary['error_rate'], 'output_tokens_per_second': throughput,
                'attempted': len(requests), 'duration_s': summary['duration_s'],
                'good_requests': good, 'good_fraction': good / len(requests),
                'goodput_requests_per_second': summary['slo']['goodput_requests_per_second']}
        groups.setdefault((run['profile'], run['concurrency']), []).append(item)
    if not groups:
        raise ValueError('Study has no comparison runs')
    cells = []
    for (profile, concurrency), runs in sorted(groups.items()):
        runs.sort(key=lambda row: row['repeat'])
        if [row['repeat'] for row in runs] != [1, 2, 3]:
            raise ValueError('Each operating point must contain repetitions 1, 2 and 3')
        cell = {'profile': profile, 'concurrency': concurrency, 'runs': runs,
                'eligible': all(row['eligible'] for row in runs),
                'reasons': sorted({reason for row in runs for reason in row['reasons']})}
        for metric in METRICS:
            values = [row[metric] for row in runs]
            cell[metric] = (_spread(values) if all(value is not None for value in values)
                            else {'values': values, 'min': None, 'median': None, 'max': None})
        cell['worst_ttft_p95_ms'] = cell['ttft_p95_ms']['max']
        cell['worst_e2e_p95_ms'] = cell['e2e_p95_ms']['max']
        cells.append(cell)
    ranked = sorted((cell for cell in cells if cell['eligible']),
                    key=lambda cell: (-cell['output_tokens_per_second']['min'],
                                      -cell['output_tokens_per_second']['median'],
                                      cell['profile'], cell['concurrency']))
    return {'schema_version': 1, 'selection_label': 'observed operating point',
            'policy': {'ttft_ms': ttft_ms, 'e2e_ms': e2e_ms, 'percentile': 95,
                       'all_repeats_required': True, 'error_rate': 0,
                       'ranking': 'Highest minimum output tokens/s, then highest median, profile name, lower concurrency.'},
            'cells': cells, 'winner': ranked[0] if ranked else None,
            'ranking': [{'profile': cell['profile'], 'concurrency': cell['concurrency']} for cell in ranked],
            'input_validation': deepcopy(model['validation']), 'limits': list(LIMITS)}


def _csv(analysis):
    cell_fields = ['profile', 'concurrency', 'eligible', 'reasons', 'worst_ttft_p95_ms', 'worst_e2e_p95_ms']
    fields = ['ttft_limit_ms', 'e2e_limit_ms', *cell_fields]
    for metric in METRICS:
        fields.extend(f'{metric}_{stat}' for stat in ('min', 'median', 'max'))
        fields.extend(f'{metric}_repeat_{repeat}' for repeat in (1, 2, 3))
    run_fields = ('good_requests', 'good_fraction', 'eligible', 'reasons', 'error_rate',
                  'attempted', 'duration_s')
    fields.extend(f'{key}_repeat_{repeat}' for key in run_fields for repeat in (1, 2, 3))
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fields, lineterminator='\n')
    writer.writeheader()
    for cell in analysis['cells']:
        row = {key: cell[key] for key in cell_fields}
        row.update(ttft_limit_ms=analysis['policy']['ttft_ms'], e2e_limit_ms=analysis['policy']['e2e_ms'])
        row['reasons'] = '; '.join(cell['reasons'])
        for metric in METRICS:
            row.update({f'{metric}_{stat}': cell[metric][stat] for stat in ('min', 'median', 'max')})
            row.update({f'{metric}_repeat_{repeat}': value
                        for repeat, value in enumerate(cell[metric]['values'], 1)})
        for run in cell['runs']:
            for key in run_fields:
                row[f'{key}_repeat_{run["repeat"]}'] = ('; '.join(run[key]) if key == 'reasons' else run[key])
        writer.writerow(row)
    return buffer.getvalue()


def _fmt(value):
    return 'missing' if value is None else f'{value:.2f}'


def _html(analysis):
    policy, winner = analysis['policy'], analysis['winner']
    if winner:
        selection = (f'{winner["profile"]}, concurrency {winner["concurrency"]}: '
                     f'{_fmt(winner["output_tokens_per_second"]["min"])} tokens/s minimum; '
                     f'{_fmt(winner["output_tokens_per_second"]["median"])} median across three runs.')
    else:
        selection = 'No observed operating point passed this policy in all three runs.'
    rows = []
    for cell in analysis['cells']:
        throughput = cell['output_tokens_per_second']
        values = [cell['profile'], cell['concurrency'], 'pass' if cell['eligible'] else 'fail',
                  f'{_fmt(throughput["min"])} / {_fmt(throughput["median"])} / {_fmt(throughput["max"])}',
                  _fmt(cell['worst_ttft_p95_ms']), _fmt(cell['worst_e2e_p95_ms']),
                  ' / '.join(f'{run["good_requests"]}/{run["attempted"]}' for run in cell['runs']),
                  '; '.join(cell['reasons']) or 'All three runs pass']
        rows.append('<tr>' + ''.join(f'<td>{escape(str(value))}</td>' for value in values) + '</tr>')
    counts = analysis['input_validation']['counts']
    limits = ''.join(f'<li>{escape(limit)}</li>' for limit in analysis['limits'])
    identity = json.dumps({'file_sha256': analysis['input_validation']['file_sha256'],
                           'provenance': analysis['input_validation']['provenance']}, indent=2, sort_keys=True)
    headings = ['Profile', 'Concurrency', 'Gate', 'Tokens/s min / median / max',
                'Worst run p95 TTFT (ms)', 'Worst run p95 E2E (ms)', 'Good requests r1 / r2 / r3', 'Reason']
    return f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Metal study SLO analysis</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;color:#18252f;background:#fff;max-width:1240px;margin:40px auto;padding:0 24px}}h1,h2{{line-height:1.2}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{border-bottom:1px solid #cdd6dd;text-align:left;padding:10px;vertical-align:top}}th{{background:#eef3f7}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}}a{{color:#13579a}}li{{margin:6px 0}}</style>
<h1>Metal study SLO analysis</h1>
<p>TTFT p95 ≤ {_fmt(policy['ttft_ms'])} ms, E2E p95 ≤ {_fmt(policy['e2e_ms'])} ms and zero errors in every repetition. These are user-selected example limits, not a production requirement.</p>
<h2>Observed operating point</h2><p>{escape(selection)}</p>
<p>{escape(policy['ranking'])} Selection is from the measured concurrency levels 1, 2 and 4; it does not estimate saturation capacity.</p>
<h2>All measured configurations</h2>
<p>Verified {counts['comparison_cases']} runs and {counts['comparison_measured_requests']} measured requests. Good requests meet both per-request limits inclusively; goodput uses each run's recorded duration. Warmups are excluded. The p95 gate can pass while an individual request misses a limit.</p>
<div class="scroll"><table><thead><tr>{''.join('<th>' + escape(heading) + '</th>' for heading in headings)}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p><a href="results.csv">CSV with all repetition values and goodput</a> · <a href="analysis.json">Analysis and verification metadata</a></p>
<h2>Limits</h2><ul>{limits}</ul>
<details><summary>Recorded identities and evidence hashes</summary><pre>{escape(identity)}</pre></details>
</html>
'''


def write_analysis(input_dir, output_dir, ttft_ms=500.0, e2e_ms=5000.0):
    ttft_ms, e2e_ms = _limit(ttft_ms, 'TTFT limit'), _limit(e2e_ms, 'E2E limit')
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise ValueError('Output directory already exists; choose a fresh directory')
    analysis = analyze_study(validate_study(Path(input_dir)), ttft_ms, e2e_ms)
    files = {'analysis.json': json.dumps(analysis, indent=2, sort_keys=True, allow_nan=False) + '\n',
             'results.csv': _csv(analysis), 'report.html': _html(analysis)}
    output.mkdir(parents=True)
    for name, content in files.items():
        (output / name).write_text(content, encoding='utf-8')
    return analysis


def main(argv=None):
    parser = argparse.ArgumentParser(description='Analyse observed operating points in a verified Metal study.')
    parser.add_argument('input_dir', type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--ttft-ms', type=float, default=500.0)
    parser.add_argument('--e2e-ms', type=float, default=5000.0)
    args = parser.parse_args(argv)
    try:
        analysis = write_analysis(args.input_dir, args.output_dir, args.ttft_ms, args.e2e_ms)
    except (StudyError, ValueError, OSError, KeyError, TypeError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 2
    winner = analysis['winner']
    selected = f'{winner["profile"]}, concurrency {winner["concurrency"]}' if winner else 'none passed'
    print(f'PASS: observed operating point: {selected}; report: {args.output_dir / "report.html"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
