from __future__ import annotations

import argparse
import csv
from datetime import datetime
from html import escape
import io
import json
from pathlib import Path
import re
from statistics import median
import sys

from .metrics import RequestResult, distribution_ms, summarize
from .study_report import (PROFILES, StudyError, digest, equal, number, parse_json,
                           prompt_sequence, request_map, require, safe_name, subset,
                           validate_server)

RATES = (0.5, 1.0, 2.0)
GROUP = 'day25-native-metal-offered-output'
PUBLISHED = {'README.md', 'f16-batched.json', 'f16-serial.json', 'q4-batched.json',
             'metadata.json', 'servers.json', 'summary.json', 'verification.json',
             'server-logs.log', 'results.csv'}
METRICS = ('successful_fraction', 'client_rejected_fraction', 'scheduler_missed_fraction',
           'request_error_rate', 'admitted_requests_per_second', 'requests_per_second',
           'output_tokens_per_second', 'arrival_ttft_p95_ms', 'arrival_e2e_p95_ms',
           'request_ttft_p95_ms', 'request_e2e_p95_ms', 'drain_s')
LIMITS = [
    'Eight-second arrival windows and three repetitions are a short probe, not sustained capacity or production SLO guarantees.',
    'The Apple M4 / 16 GB host ran on battery, 79% to 74%; thermals, power and background load were uncontrolled.',
    'Successful-response latency is conditional on admission and success. Client rejections and scheduler misses are separate outcomes, not zero-latency responses or server failures.',
    'The client caps unfinished work at four. Synchronous journal flush/fsync occurs before worker release and affects admission, occupancy and drain throughput.',
    'Whiskers show observed min/max of three run values. Latency points are medians of per-run p95 values, not pooled percentiles or confidence intervals.',
    'Throughput at low offered rates is demand-limited. Profiles change slots, batching and total context together; comparisons do not isolate a single causal toggle.',
    'Parsed client responses and source/log integrity are checked offline; unsigned hashes do not independently authenticate the measurements. No new answer-quality evaluation was run.',
    'Native Apple Metal and GGUF Q4_K_M results remain separate from the closed-loop study and CPU Kubernetes check. NVIDIA/vLLM, AWQ and GPU Kubernetes remain unverified.',
]


def load_evidence(directory):
    directory = Path(directory)
    require(directory.is_dir() and not directory.is_symlink(), 'Evidence directory is missing or a symlink')
    path = directory / 'manifest.json'
    require(path.is_file() and not path.is_symlink(), 'Missing regular manifest.json')
    data = path.read_bytes()
    manifest = parse_json(data, 'manifest.json')
    published = manifest['published']
    require(set(published) == PUBLISHED, 'Published evidence file set differs')
    payloads, hashes = {}, {'manifest.json': digest(data)}
    for name, record in sorted(published.items()):
        safe_name(name, basename=True)
        path = directory / name
        require(path.is_file() and not path.is_symlink(), f'{name}: missing regular file')
        data = path.read_bytes()
        require(type(record['bytes']) is int and len(data) == record['bytes'] and
                digest(data) == record['sha256'], f'{name}: SHA-256 or byte count differs')
        hashes[name] = digest(data)
        payloads[name] = parse_json(data, name) if name.endswith('.json') else data
    sources, locations = {}, {}
    for name, value in payloads.items():
        if isinstance(value, dict) and 'files' in value:
            require(set(value) == {'files'} and isinstance(value['files'], dict), f'{name}: invalid collection')
            for original, content in value['files'].items():
                safe_name(original)
                require(original not in sources, f'Duplicate original artifact: {original}')
                sources[original], locations[original] = content, (name, original)
    logs, offset = payloads['server-logs.log'], 0
    while offset < len(logs):
        header = re.match(rb'===== ([^\n]+) \((\d+) bytes\) =====\n', logs[offset:])
        require(header is not None, 'Invalid byte-counted server log header')
        original = safe_name(header[1].decode('utf-8'))
        start, size = offset + header.end(), int(header[2])
        content = logs[start:start + size]
        require(len(content) == size and original not in sources, 'Truncated or duplicate server log')
        sources[original], locations[original] = content.decode('utf-8'), ('server-logs.log', original)
        offset = start + size
        require(logs[offset:offset + 1] == b'\n', 'Invalid server log separator')
        offset += 1
    for name in ('summary.json', 'verification.json'):
        require(name not in sources, f'Duplicate original artifact: {name}')
        sources[name], locations[name] = payloads[name], (name, None)
    require(len(sources) == manifest['original_artifact_count'] == 311 and
            set(sources) == set(manifest['sources']), 'Original artifact coverage differs')
    for original, record in manifest['sources'].items():
        safe_name(original)
        equal([record['published_file'], record['entry']], list(locations[original]), original)
        require(type(record['bytes']) is int and record['bytes'] >= 0 and
                all(isinstance(record[key], str) and re.fullmatch('[0-9a-f]{64}', record[key])
                    for key in ('sha256', 'redacted_sha256')), f'{original}: invalid source identity')
        require(record['format'] in ('json', 'jsonl', 'text'), f'{original}: invalid format')
        if record['format'] == 'text':
            redacted = sources[original]
        elif record['format'] == 'jsonl':
            require(isinstance(sources[original], list), f'{original}: invalid JSONL collection')
            redacted = ''.join(json.dumps(row, allow_nan=False) + '\n' for row in sources[original])
        else:
            redacted = json.dumps(sources[original], indent=2, allow_nan=False) + '\n'
        require(digest(redacted.encode()) == record['redacted_sha256'], f'{original}: redacted source digest differs')
    checksums = sources['checksums.json']
    require(set(checksums) == set(sources) - {'checksums.json'}, 'Original checksum inventory differs')
    for original, value in checksums.items():
        equal(value, manifest['sources'][original]['sha256'], f'{original} original checksum')
    return sources, hashes, manifest, payloads['results.csv']


def power_source(value, label):
    observation = value.get('power', value)
    subset(observation, {'argv': ['pmset', '-g', 'batt']}, label)
    text = observation['stdout']
    require(isinstance(text, str) and isinstance(observation['stderr'], str), f'{label}: invalid power observation')
    first = text.splitlines()[:1]
    source = 'unknown'
    if observation['returncode'] == 0 and first:
        if first[0] == "Now drawing from 'AC Power'":
            source = 'ac'
        elif first[0] == "Now drawing from 'Battery Power'":
            source = 'battery'
    equal(value['power_source'], source, f'{label} power label')
    return source


def validate_case(sources, design, config, lock, plan):
    repeat, profile, rate = (design[key] for key in ('repeat', 'profile', 'rate_rps'))
    prefix = f'comparisons/r{repeat}-{profile}-rps{rate:g}'
    raw = sources[prefix + '/raw.json']
    command = sources[f'servers/r{repeat}-{profile}/runtime/command.json']
    port = command[command.index('--port') + 1]
    require(port.isdecimal() and 0 < int(port) <= 65535, f'{prefix}: invalid server port')
    count, window = int(rate * config['window_s']), float(config['window_s'])
    subset(raw, {'schema_version': 1, 'schema_kind': 'offered_load', 'synthetic': False,
           'label': prefix.split('/')[-1], 'backend': 'llama_cpp', 'model': 'inference-model',
           'study_warmup_requests': 4}, prefix)
    settings = sources[prefix + '/case-config.json']
    subset(settings, {'base_url': f'http://127.0.0.1:{port}', 'label': raw['label'], 'backend': 'llama_cpp',
           'model': 'inference-model', 'num_requests': count, 'rate_rps': rate, 'max_inflight': 4,
           'max_tokens': 64, 'warmup_requests': 0, 'timeout_s': config['budgets_s']['request'],
           'seed': 42, 'ignore_eos': True, 'ttft_slo_ms': 500.0, 'e2e_slo_ms': 5000.0,
           'comparison_group': GROUP}, prefix + ' config')
    require(settings['workload'].endswith('/workload.jsonl'), f'{prefix}: workload path differs')
    equal(raw['config'], {**settings, 'workload_sha256': plan['workload_sha256']}, prefix + ' recorded config')
    slots, quant = (1 if profile == 'f16-serial' else 4), ('Q4_K_M' if profile == 'q4-batched' else 'F16')
    subset(raw['environment'], {'runtime_kind': 'native_metal', 'accelerator': 'Apple Metal',
           'model_id': lock['model']['id'], 'model_revision': lock['model']['revision'],
           'model_sha256': config['identities']['q4_sha256' if quant == 'Q4_K_M' else 'f16_sha256'],
           'runtime_commit': lock['runtime']['commit'], 'profile': profile, 'slots': slots,
           'quantization': quant, 'context_per_slot': 2048, 'cache_prompt': False,
           'sampler_seed': 42, 'prompt_selection_seed': 42, 'temperature': 0, 'context_shift': False,
           'client_os': 'Darwin', 'client_machine': 'arm64'}, prefix + ' environment')
    equal(sources[prefix + '/prompts.json'], prompt_sequence(config['prompts'], count, 4), prefix + ' prompts')
    rows = raw['arrivals']
    require(isinstance(rows, list) and len(rows) == count and
            [row['request_id'] for row in rows] == list(range(count)), f'{prefix}: arrival IDs differ')
    outcomes = dict.fromkeys(('successful', 'failed', 'scheduler_missed', 'client_inflight_rejected'), 0)
    responses, completed = [], []
    previous_decision = 0.0
    for row in rows:
        require(set(row) == {'request_id', 'scheduled_offset_s', 'decision_offset_s', 'decision_lateness_s',
                'outcome', 'worker_started_offset_s', 'completed_offset_s', 'lateness_s', 'arrival_ttft_s',
                'arrival_e2e_s', 'result'}, f'{prefix}: arrival fields differ')
        request_id = row['request_id']
        require(type(request_id) is int and row['outcome'] in outcomes, f'{prefix}: invalid arrival')
        outcomes[row['outcome']] += 1
        planned, decision = (number(row[key], prefix + ' ' + key) for key in ('scheduled_offset_s', 'decision_offset_s'))
        equal(planned, request_id / rate, prefix + ' planned arrival', True)
        require(decision >= planned and decision >= previous_decision, f'{prefix}: decision precedes schedule/order')
        previous_decision = decision
        equal(row['decision_lateness_s'], max(0.0, decision - planned), prefix + ' decision lateness', True)
        if row['outcome'] in ('scheduler_missed', 'client_inflight_rejected'):
            require(all(row[key] is None for key in ('result', 'worker_started_offset_s', 'completed_offset_s',
                    'lateness_s', 'arrival_ttft_s', 'arrival_e2e_s')), f'{prefix}: client drop contains response/timing')
            if row['outcome'] == 'scheduler_missed':
                require(decision + 1e-8 >= planned + 1 / rate, f'{prefix}: scheduler miss precedes slot expiry')
            continue
        require(row['outcome'] == 'successful', f'{prefix}: recorded request failure')
        request_map([row['result']], [request_id], prefix + ' response')
        start, finish = (number(row[key], prefix + ' ' + key) for key in ('worker_started_offset_s', 'completed_offset_s'))
        require(start >= decision and finish >= start and finish - start + 1e-6 >= row['result']['e2e_s'],
                f'{prefix}: inconsistent worker/HTTP duration')
        equal(row['lateness_s'], max(0.0, start - planned), prefix + ' worker lateness', True)
        equal(row['arrival_ttft_s'], row['lateness_s'] + row['result']['ttft_s'], prefix + ' arrival TTFT', True)
        equal(row['arrival_e2e_s'], row['lateness_s'] + row['result']['e2e_s'], prefix + ' arrival E2E', True)
        require(sum(end > decision for end in completed) < 4, f'{prefix}: inflight limit exceeded')
        completed.append(finish)
        responses.append(row['result'])
    require(responses and not outcomes['failed'], f'{prefix}: no successes or failed request')
    measured = request_map(responses, [row['request_id'] for row in responses], prefix + ' measured')
    warmed = request_map(sources[prefix + '/warmups.json'], range(-4, 0), prefix + ' warmups')
    journal = request_map(sources[prefix + '/requests.jsonl'], list(measured) + list(warmed), prefix + ' journal')
    equal(journal, {**measured, **warmed}, prefix + ' journal')
    equal(sources[prefix + '/journal-state.json'], {'responses_journaled': len(journal), 'watchdog_expired': False}, prefix + ' journal state')
    duration = number(raw['admitted_summary']['duration_s'], prefix + ' duration', True)
    require(window <= duration <= config['budgets_s']['case'] and duration >= max(completed),
            f'{prefix}: duration excludes window/drain or exceeds budget')
    admitted = summarize([RequestResult(**row) for row in sorted(responses, key=lambda row: row['request_id'])],
                         duration, settings['ttft_slo_ms'], settings['e2e_slo_ms'])
    arrival = {'scheduled': count, 'admitted': len(responses), **outcomes, 'window_s': window,
               'drain_s': max(0.0, duration - window), 'offered_requests_per_second': count / window,
               'admitted_requests_per_second': len(responses) / window,
               'arrival_ttft_ms': distribution_ms(row['arrival_ttft_s'] for row in rows if row['outcome'] == 'successful'),
               'arrival_e2e_ms': distribution_ms(row['arrival_e2e_s'] for row in rows if row['outcome'] == 'successful')}
    equal(raw['arrival_summary'], arrival, prefix + ' arrival summary', True)
    equal(raw['admitted_summary'], admitted, prefix + ' admitted summary', True)
    power = {side: power_source(sources[f'{prefix}/power-{side}.json'], prefix + ' ' + side) for side in ('before', 'after')}
    equal(raw['power_observations'], power, prefix + ' power observations')
    return {**design, 'arrival_summary': arrival, 'admitted_summary': admitted,
            'power_observations': power, 'artifact': prefix + '/raw.json'}


def run_metrics(row):
    arrival, admitted = row['arrival_summary'], row['admitted_summary']
    return {'successful_fraction': arrival['successful'] / arrival['scheduled'],
            'client_rejected_fraction': arrival['client_inflight_rejected'] / arrival['scheduled'],
            'scheduler_missed_fraction': arrival['scheduler_missed'] / arrival['scheduled'],
            'request_error_rate': admitted['error_rate'],
            'admitted_requests_per_second': arrival['admitted_requests_per_second'],
            'requests_per_second': admitted['requests_per_second'],
            'output_tokens_per_second': admitted['output_tokens_per_second'],
            'arrival_ttft_p95_ms': arrival['arrival_ttft_ms']['p95'],
            'arrival_e2e_p95_ms': arrival['arrival_e2e_ms']['p95'],
            'request_ttft_p95_ms': admitted['ttft_ms']['p95'],
            'request_e2e_p95_ms': admitted['e2e_ms']['p95'], 'drain_s': arrival['drain_s']}


def validate_study(directory):
    try:
        return _validate_study(Path(directory))
    except StudyError:
        raise
    except (KeyError, TypeError, IndexError, AttributeError, UnicodeError, OSError, ValueError) as error:
        raise StudyError(f'Invalid offered-load evidence: {error}') from error


def _validate_study(directory):
    sources, hashes, manifest, stored_csv = load_evidence(directory)
    config, lock, prepared, plan, verification = (sources[name] for name in
        ('study-config.json', 'runtime-lock.json', 'prepared.json', 'frozen-plan.json', 'verification.json'))
    subset(config, {'schema_version': 1, 'repetitions': 3, 'rate_rps': [0.5, 1.0, 2.0], 'window_s': 8,
           'max_inflight': 4, 'warmup_requests': 4, 'max_tokens': 64, 'seed': 42}, 'study config')
    require(len(config['prompts']) == 4 and all(isinstance(p, str) and p.strip() for p in config['prompts']), 'Expected four prompts')
    equal(config['budgets_s'], {'overall': 900, 'startup': 120, 'case': 50, 'request': 20}, 'budgets')
    identities = config['identities']
    require(set(identities) == {'runtime_commit', 'source_archive_sha256', 'lock_sha256', 'server_sha256',
            'quantizer_sha256', 'f16_sha256', 'q4_sha256'}, 'Recorded identity fields differ')
    for key, value in identities.items():
        require(isinstance(value, str) and re.fullmatch('[0-9a-f]{40}' if key == 'runtime_commit' else '[0-9a-f]{64}', value), 'Invalid identity')
        equal(prepared[key], value, 'prepared ' + key)
    equal(lock['runtime']['commit'], identities['runtime_commit'], 'runtime commit')
    equal(lock['model']['sha256'], identities['f16_sha256'], 'F16 parent hash')
    subset(prepared, {'model_id': lock['model']['id'], 'model_revision': lock['model']['revision']}, 'model identity')
    subset(prepared['quantization'], {'parent_sha256': identities['f16_sha256'], 'sha256': identities['q4_sha256'],
           'quantizer_sha256': identities['quantizer_sha256'], 'runtime_commit': identities['runtime_commit'],
           'quantization': 'Q4_K_M'}, 'Q4 derivation')
    equal(sources['source-files.json']['configs/local-runtime-lock.json'], identities['lock_sha256'], 'source lock identity')
    require(len(sources['source-files.json']) == 10, 'Runtime source inventory differs')
    for name, value in sources['source-files.json'].items():
        safe_name(name)
        require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'Invalid runtime source hash')
    version = sources['runtime-version.json']
    require(version['returncode'] == 0 and identities['runtime_commit'][:7] in version['stdout'] + version['stderr'], 'Recorded runtime version differs')
    require(sources['day19-vm.json']['returncode'] != 0 and 'not running' in sources['day19-vm.json']['stderr'], 'Day 19 VM was not recorded stopped')
    subset(plan, {'schema_version': 1, 'comparison_group': GROUP, 'window_s': 8, 'max_inflight': 4,
           'arrivals_per_rate': {'0.5': 4, '1.0': 8, '2.0': 16}, 'scheduled_arrivals': 252,
           'warmups_per_case': 4, 'total_warmup_requests': 108, 'max_tokens': 64,
           'ignore_eos': True, 'cache_prompt': False, 'temperature': 0, 'seed': 42,
           'power_policy': 'record_observations; AC recommended, battery allowed',
           'downloads': False, 'builds': False, 'vm_start': False}, 'frozen plan')
    equal(plan['config_sha256'], manifest['sources']['study-config.json']['sha256'], 'frozen config hash')
    equal(sources['workload.jsonl'], [{'prompt': p} for p in config['prompts']], 'workload prompts')
    workload_hash = digest(''.join(json.dumps(row) + '\n' for row in sources['workload.jsonl']).encode())
    equal(plan['workload_sha256'], workload_hash, 'frozen workload hash')
    equal(workload_hash, manifest['sources']['workload.jsonl']['sha256'], 'workload source hash')
    equal(plan['prompts_by_rate'], {str(rate): prompt_sequence(config['prompts'], int(rate * 8), 4)['measured'] for rate in RATES}, 'frozen prompts')
    order = [{'repeat': r + 1, 'profile': PROFILES[(p + r) % 3], 'rate_rps': RATES[(i + r) % 3]}
             for r in range(3) for p in range(3) for i in range(3)]
    equal(plan['order'], order, 'frozen 27-case order')
    equal(verification['status'], 'pass', 'recorded collection status')
    started, finished = (datetime.fromisoformat(verification[key]) for key in ('started_at', 'finished_at'))
    require(started.tzinfo is not None and finished.tzinfo is not None and started < finished and
            (finished - started).total_seconds() <= config['budgets_s']['overall'], 'Invalid collection timestamps/budget')
    runs = [validate_case(sources, row, config, lock, plan) for row in order]
    equal(sources['progress.json'], runs, 'recorded progress', True)
    equal(sources['summary.json'], runs, 'recorded summary', True)
    expected_raw = {row['artifact'] for row in runs}
    require({name for name in sources if name.startswith('comparisons/') and name.endswith('/raw.json')} == expected_raw,
            'Case inventory differs from the 27-case grid')
    seen_ids, prompt_tokens = set(), {}
    for row in runs:
        raw = sources[row['artifact']]
        run_id = raw['run_id']
        require(isinstance(run_id, str) and re.fullmatch('[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', run_id)
                and run_id not in seen_ids, 'Missing or duplicate run ID')
        seen_ids.add(run_id)
        created = datetime.fromisoformat(raw['created_at'])
        require(created.tzinfo is not None and started <= created <= finished, 'Run timestamp outside collection')
        prefix = row['artifact'].removesuffix('/raw.json')
        prompts = sources[prefix + '/prompts.json']
        by_id = {item['request_id']: item['prompt'] for values in prompts.values() for item in values}
        for response in sources[prefix + '/requests.jsonl']:
            prompt, tokens = by_id[response['request_id']], response['prompt_tokens']
            equal(tokens, prompt_tokens.setdefault(prompt, tokens), prefix + ' shared prompt token count')
    for repeat in range(1, 4):
        for profile in PROFILES:
            prefix = f'servers/r{repeat}-{profile}'
            validate_server(sources, prefix + '/runtime', profile, lock)
            for side in ('before', 'after'):
                host = sources[f'{prefix}/host-{side}.json']
                subset(host, {'system': 'Darwin', 'machine': 'arm64', 'chip': 'Apple M4', 'memory': '16 GB'}, prefix + ' host')
                power_source(host, prefix + ' ' + side)
    hosts = {side: sources[f'host-{side}.json'] for side in ('before', 'after')}
    for side, host in hosts.items():
        subset(host, {'system': 'Darwin', 'machine': 'arm64', 'chip': 'Apple M4', 'memory': '16 GB'}, side + ' host')
        require(power_source(host, side + ' host') == 'battery', 'Recorded battery limitation differs')
    require('79%; discharging' in hosts['before']['power']['stdout'] and
            '74%; discharging' in hosts['after']['power']['stdout'], 'Recorded battery endpoints differ')
    powers = sorted({value for row in runs for value in row['power_observations'].values()})
    counts = {'comparison_cases': len(runs), 'scheduled_arrivals': sum(row['arrival_summary']['scheduled'] for row in runs),
              'successful_completions': sum(row['arrival_summary']['successful'] for row in runs),
              'client_inflight_rejections': sum(row['arrival_summary']['client_inflight_rejected'] for row in runs),
              'scheduler_misses': sum(row['arrival_summary']['scheduler_missed'] for row in runs),
              'request_failures': sum(row['arrival_summary']['failed'] for row in runs), 'warmups': 4 * len(runs),
              'server_sessions': 9, 'source_artifacts': len(sources), 'published_files': len(hashes)}
    subset(verification['evidence'], {'comparison_cases': counts['comparison_cases'], 'scheduled_arrivals': counts['scheduled_arrivals'],
           'warmups': counts['warmups'], 'power_sources_observed': powers, 'power_policy': plan['power_policy'], 'scope': plan['scope']}, 'verification counts')
    expected_csv = _source_csv(runs)
    reader, expected = list(csv.reader(io.StringIO(stored_csv.decode()))), list(csv.reader(io.StringIO(expected_csv)))
    require(len(reader) == len(expected) and reader[0] == expected[0], 'Recorded CSV shape differs')
    for actual, wanted in zip(reader[1:], expected[1:]):
        require(len(actual) == len(wanted), 'Recorded CSV column count differs')
        for index, (a, b) in enumerate(zip(actual, wanted)):
            if index in (1, 16, 17):
                equal(a, b, 'recorded CSV text')
            else:
                equal(float(a), float(b), 'recorded CSV number', True)
    cells = []
    for profile in PROFILES:
        for rate in RATES:
            group = [run_metrics(row) for row in sorted(runs, key=lambda row: row['repeat'])
                     if row['profile'] == profile and row['rate_rps'] == rate]
            metrics = {name: {'values': [number(row[name], name) for row in group],
                       'median': median(row[name] for row in group), 'min': min(row[name] for row in group),
                       'max': max(row[name] for row in group)} for name in METRICS}
            totals = {key: sum(row['arrival_summary'][key] for row in runs if row['profile'] == profile and row['rate_rps'] == rate)
                      for key in ('scheduled', 'successful', 'failed', 'client_inflight_rejected', 'scheduler_missed')}
            cells.append({'profile': profile, 'rate_rps': rate, 'repetitions': 3, 'totals': totals, 'metrics': metrics})
    validation = {'schema_version': 1, 'status': 'pass', 'counts': counts, 'file_sha256': hashes,
                  'power': {'before': hosts['before']['power'], 'after': hosts['after']['power'], 'case_sources': powers},
                  'provenance': {'host': {key: hosts['before'][key] for key in ('chip', 'memory', 'macos', 'python')},
                     'identities': identities, 'source_files': sources['source-files.json'],
                     'original_archive_sha256': manifest['original_archive_sha256']},
                  'session_duration_s': (finished - started).total_seconds(), 'limits': LIMITS,
                  'integrity_scope': 'Published bytes, complete source mapping, reconstructed redacted source serialization, byte-counted logs, request journals, controls and recomputed summaries. Original archive identities remain recorded; no independent authenticity claim.'}
    return {'runs': runs, 'cells': cells, 'validation': validation}


def _source_csv(runs):
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer, lineterminator='\n')
    writer.writerow(['repeat', 'profile', 'offered_rps', 'scheduled', 'successful', 'failed',
                     'client_inflight_rejected', 'scheduler_missed', 'window_s', 'drain_s',
                     'duration_s', 'output_tokens_per_second', 'request_ttft_p95_ms',
                     'request_e2e_p95_ms', 'arrival_ttft_p95_ms', 'arrival_e2e_p95_ms', 'power_before', 'power_after'])
    for row in runs:
        a, b, power = row['arrival_summary'], row['admitted_summary'], row['power_observations']
        writer.writerow([row['repeat'], row['profile'], row['rate_rps'],
                         *[a[key] for key in ('scheduled', 'successful', 'failed', 'client_inflight_rejected',
                                             'scheduler_missed', 'window_s', 'drain_s')],
                         b['duration_s'], b['output_tokens_per_second'], b['ttft_ms']['p95'], b['e2e_ms']['p95'],
                         a['arrival_ttft_ms']['p95'], a['arrival_e2e_ms']['p95'], power['before'], power['after']])
    return buffer.getvalue()


def render_charts(cells):
    colors = ('#2563a6', '#d36a15', '#13836c')
    panels = [('successful_fraction', 'Successful / scheduled · %', 100),
              ('client_rejected_fraction', 'Client rejected / scheduled · %', 100),
              ('scheduler_missed_fraction', 'Scheduler missed / scheduled · %', 100),
              ('output_tokens_per_second', 'Output throughput · tokens/s', 1),
              ('arrival_ttft_p95_ms', 'Arrival TTFT · p95 ms', 1),
              ('arrival_e2e_p95_ms', 'Arrival E2E · p95 ms', 1)]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 800" role="img" aria-labelledby="chart-title chart-desc">',
             '<title id="chart-title">Metal offered-arrival probe</title>',
             '<desc id="chart-desc">Admission outcomes, full-drain throughput and successful-response arrival latency. Medians of three run values; min/max whiskers. Profiles: ' + ', '.join(escape(profile) for profile in dict.fromkeys(cell['profile'] for cell in cells)) + '.</desc>',
             '<rect width="1080" height="800" fill="#fff"/><g font-family="system-ui,sans-serif" fill="#18202a">']
    for panel, (metric, title, scale) in enumerate(panels):
        left, top, width, height = 65 + (panel % 3) * 355, 65 + (panel // 3) * 340, 265, 225
        maximum = 100 if scale == 100 else max(1, max(cell['metrics'][metric]['max'] for cell in cells) * 1.15)
        y = lambda value: top + height - value / maximum * height
        parts.append(f'<text x="{left}" y="{top - 30}" font-size="14" font-weight="600">{title}</text>')
        for step in range(5):
            value = maximum * step / 4
            parts.append(f'<path d="M{left} {y(value):.2f}h{width}" stroke="#e0e5e9"/><text x="{left - 7}" y="{y(value) + 4:.2f}" text-anchor="end" font-size="10">{value:.0f}</text>')
        for pi, profile in enumerate(PROFILES):
            points = []
            for ri, rate in enumerate(RATES):
                x = left + 25 + ri * 103 + (pi - 1) * 6
                cell = next((cell for cell in cells if cell['profile'] == profile and cell['rate_rps'] == rate), None)
                if cell is None:
                    continue
                value = cell['metrics'][metric]
                low, high, middle = (y(value[key] * scale) for key in ('min', 'max', 'median'))
                points.append(f'{x},{middle:.2f}')
                parts.append(f'<path d="M{x} {high:.2f}V{low:.2f}M{x - 4} {high:.2f}h8M{x - 4} {low:.2f}h8" stroke="{colors[pi]}" fill="none"/><circle cx="{x}" cy="{middle:.2f}" r="4" fill="{colors[pi]}"><title>{escape(profile)}: {value["median"] * scale:.3f}</title></circle>')
            parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[pi]}" stroke-width="1.5"/>')
        for ri, rate in enumerate(RATES):
            parts.append(f'<text x="{left + 25 + ri * 103}" y="{top + height + 25}" text-anchor="middle" font-size="12">{rate:g}</text>')
        parts.append(f'<text x="{left + width / 2}" y="{top + height + 48}" text-anchor="middle" font-size="12">Offered requests/s · eight-second window</text>')
    for i, profile in enumerate(PROFILES):
        parts.append(f'<circle cx="{200 + i * 290}" cy="737" r="5" fill="{colors[i]}"/><text x="{212 + i * 290}" y="742" font-size="13">{escape(profile)}</text>')
    parts.append('<text x="540" y="778" text-anchor="middle" font-size="12">Conditional latency: successes only. Drops stay visible above. Whiskers are observed min/max.</text></g></svg>')
    return '\n'.join(parts) + '\n'


def render_html(model):
    def table(headers, rows):
        return '<div class="scroll"><table><thead><tr>' + ''.join(f'<th>{escape(str(h))}</th>' for h in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{escape(str(v))}</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table></div>'
    validation, cells = model['validation'], model['cells']
    count = validation['counts']
    groups, runs = [], []
    for cell in cells:
        t, metrics = cell['totals'], cell['metrics']
        groups.append([cell['profile'], f'{cell["rate_rps"]:g}', t['scheduled'], t['successful'],
                       t['client_inflight_rejected'], t['scheduler_missed'], t['failed'],
                       f'{metrics["output_tokens_per_second"]["median"]:.2f}',
                       f'{metrics["arrival_e2e_p95_ms"]["median"]:.1f}'])
    for row in model['runs']:
        a, b = row['arrival_summary'], row['admitted_summary']
        runs.append([row['repeat'], row['profile'], f'{row["rate_rps"]:g}', a['scheduled'], a['successful'],
                     a['client_inflight_rejected'], a['scheduler_missed'], a['failed'], f'{a["drain_s"]:.3f}',
                     f'{b["output_tokens_per_second"]:.3f}', f'{a["arrival_e2e_ms"]["p95"]:.1f}',
                     f'{b["e2e_ms"]["p95"]:.1f}'])
    metrics = [[cell['profile'], f'{cell["rate_rps"]:g}', name, f'{value["median"]:.4f}',
                f'{value["min"]:.4f} – {value["max"]:.4f}', ', '.join(f'{v:.4f}' for v in value['values'])]
               for cell in cells for name, value in cell['metrics'].items()]
    return f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Inference Lab · Metal offered-arrival probe</title>
<style>body{{max-width:1160px;margin:36px auto;padding:0 20px;font:16px/1.55 system-ui,sans-serif;color:#18202a;background:#fff}}h1{{line-height:1.2}}h2{{margin-top:32px}}.meta{{color:#4c5864}}svg{{width:100%;height:auto}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:9px 12px;border-bottom:1px solid #dfe5e9;text-align:left;vertical-align:top}}th{{background:#f0f4f7}}pre{{overflow:auto;padding:16px;background:#f0f4f7;font-size:12px}}a{{color:#2563a6}}li{{margin:8px 0}}</style>
<h1>Metal offered-arrival probe</h1><p class="meta">Qwen2.5-1.5B · Apple M4 / 16 GB · llama.cpp · 13 December 2026 (Sydney)</p>
<p>Recomputed {count['comparison_cases']} saved cases: {count['scheduled_arrivals']} scheduled arrivals, {count['successful_completions']} successful responses, {count['client_inflight_rejections']} client rejections, {count['scheduler_misses']} scheduler misses and {count['request_failures']} request failures. All {count['warmups']} excluded warmups succeeded. Battery: 79% → 74%. This report runs offline; it collects no new measurements.</p>
{render_charts(cells)}
<h2>Observed outcomes</h2><p>Counts total three repetitions; timing and throughput columns are medians of three run values. These short cases do not establish sustained capacity.</p>
{table(['Profile', 'Offered rps', 'Scheduled', 'Successful', 'Client rejected', 'Scheduler missed', 'Request failed', 'Output tokens/s', 'Arrival E2E p95 ms'], groups)}
<h2>Timing and denominators</h2><p>Offered rate = scheduled / 8 seconds. Admitted rate = admitted / 8 seconds. Completed requests/s and output tokens/s use the full 8-second window + drain, including client and journal overhead. Drain is all recorded elapsed time beyond the arrival window.</p>
<p>Request-call latency times the HTTP stream. Arrival latency = worker start lateness from the planned arrival + request-call latency. Both latency distributions include successful responses only. Client rejection fraction = rejected / scheduled; scheduler miss fraction = missed / scheduled. Request error rate = failed / admitted. A zero request error rate does not imply all offered arrivals were served.</p>
<h2>All 27 runs</h2><p>Raw per-run p95 values are shown below; no pooled percentile is computed. <a href="results.csv" download>CSV with every metric and repetition</a> · <a href="validation.json">Integrity and validation metadata</a></p>
{table(['Repeat', 'Profile', 'Offered rps', 'Scheduled', 'Successful', 'Client rejected', 'Scheduler missed', 'Failed', 'Drain s', 'Output tokens/s', 'Arrival E2E p95 ms', 'Request E2E p95 ms'], runs)}
<details><summary>All aggregate metrics, observed ranges and repetition values</summary>{table(['Profile', 'Offered rps', 'Metric', 'Median', 'Min–max', 'Repeats 1, 2, 3'], metrics)}</details>
<h2>Limits</h2><ul>{''.join('<li>' + escape(limit) + '</li>' for limit in validation['limits'])}</ul>
<h2>Recorded identities</h2><p>{escape(validation['integrity_scope'])}</p><pre>{escape(json.dumps(validation['provenance'], indent=2, sort_keys=True))}</pre>
</html>
'''


def write_report(directory, output_dir):
    directory, output_dir = Path(directory), Path(output_dir)
    require(not output_dir.exists() and not output_dir.is_symlink(), 'Output directory already exists; choose a fresh path')
    require(not output_dir.resolve().is_relative_to(directory.resolve()), 'Output must be outside the evidence directory')
    model = validate_study(directory)
    rendered = {'report.html': render_html(model), 'charts.svg': render_charts(model['cells']),
                'results.csv': _source_csv(model['runs']),
                'validation.json': json.dumps(model['validation'], indent=2, sort_keys=True, allow_nan=False) + '\n'}
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, text in rendered.items():
        (output_dir / name).write_text(text, encoding='utf-8')
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description='Verify saved Metal offered-arrival evidence and generate an offline report.')
    parser.add_argument('input_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        model = write_report(args.input_dir, args.output_dir)
    except (StudyError, OSError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 2
    print(f'PASS: {model["validation"]["counts"]["comparison_cases"]} offered-load cases verified; {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
