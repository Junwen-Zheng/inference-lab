from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import random
import re
from statistics import median
import sys
from html import escape

from .metrics import RequestResult, summarize

PROFILES = ('f16-serial', 'f16-batched', 'q4-batched')
PUBLISHED = {'README.md', 'answers.json', 'f16-batched.json', 'f16-serial.json',
             'metadata.json', 'pilot.json', 'q4-batched.json', 'server-logs.log',
             'servers.json', 'summary.json', 'verification.json'}
METRICS = {'requests_per_second': ('requests_per_second',),
           'output_tokens_per_second': ('output_tokens_per_second',),
           'ttft_p50_ms': ('ttft_ms', 'p50'), 'ttft_p95_ms': ('ttft_ms', 'p95'),
           'e2e_p50_ms': ('e2e_ms', 'p50'), 'e2e_p95_ms': ('e2e_ms', 'p95'),
           'tpot_p95_ms': ('tpot_ms', 'p95'),
           'slo_goodput_requests_per_second': ('slo', 'goodput_requests_per_second'),
           'error_rate': ('error_rate',)}
LIMITS = [
    'The Apple M4 / 16 GB host started on battery at 74%; power state and thermals were not controlled.',
    'A frozen shared request count per case, four warmups and three repetitions; fixed 64-token outputs with EOS ignored.',
    'Closed-loop local HTTP: wall-clock throughput includes client scheduling and synchronous journal writes; request latencies time the HTTP stream.',
    'p95 means the median of three per-run p95 values, not a pooled percentile. Whiskers are observed min/max, not confidence intervals.',
    'Profiles change slot count, batching and total context allocation together; ratios describe configured profiles, not an isolated causal toggle.',
    'Eight paired toy tasks per format are a smoke check, not a general quality evaluation. Parsed responses are retained, not wire-level SSE frames.',
    'Model/source hashes are recorded identities; model weights are not bundled. Unsigned checksums establish file integrity, not independent authenticity.',
    'These are native Apple Metal results. CPU Kubernetes was verified separately; NVIDIA/vLLM, AWQ and GPU Kubernetes remain unverified.',
]


class StudyError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise StudyError(message)


def equal(actual, expected, label, approximate=False):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), f'{label}: fields differ')
        for key in expected:
            equal(actual[key], expected[key], f'{label}.{key}', approximate)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f'{label}: count differs')
        for index, value in enumerate(expected):
            equal(actual[index], value, f'{label}[{index}]', approximate)
    elif approximate and type(expected) in (float, int) and type(actual) in (float, int):
        require(math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9),
                f'{label}: numeric value differs')
    else:
        require(type(actual) is type(expected) and actual == expected, f'{label}: value differs')


def subset(actual, expected, label):
    require(isinstance(actual, dict), f'{label}: expected object')
    for key, value in expected.items():
        equal(actual.get(key), value, f'{label}.{key}')


def number(value, label, positive=False):
    require(type(value) in (int, float) and math.isfinite(value) and
            (value > 0 if positive else value >= 0), f'{label}: invalid finite number')
    return value


def safe_name(value, basename=False):
    require(isinstance(value, str) and value and '\\' not in value and
            not PurePosixPath(value).is_absolute() and
            all(part not in ('', '.', '..') for part in value.split('/')) and
            (not basename or '/' not in value), 'Unsafe evidence path')
    return value


def digest(value):
    return hashlib.sha256(value).hexdigest()


def parse_json(data, label):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f'{label}: duplicate JSON key {key}')
            result[key] = value
        return result
    def invalid(value):
        raise StudyError(f'{label}: non-finite JSON number {value}')
    def finite_float(value):
        result = float(value)
        require(math.isfinite(result), f'{label}: non-finite JSON number')
        return result
    try:
        return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid, parse_float=finite_float)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise StudyError(f'{label}: invalid JSON') from error


def load_evidence(directory):
    require(not directory.is_symlink() and directory.is_dir(), 'Evidence directory is missing or a symlink')
    path = directory / 'manifest.json'
    require(not path.is_symlink() and path.is_file(), 'Missing regular manifest.json')
    manifest_bytes = path.read_bytes()
    manifest = parse_json(manifest_bytes, 'manifest.json')
    published = manifest['published']
    require(set(published) == PUBLISHED, 'Published evidence file set differs')
    payloads, hashes = {}, {'manifest.json': digest(manifest_bytes)}
    for name, record in sorted(published.items()):
        safe_name(name, basename=True)
        path = directory / name
        require(not path.is_symlink() and path.is_file(), f'{name}: missing regular file')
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
    logs = payloads['server-logs.log']
    offset = 0
    while offset < len(logs):
        header = re.match(rb'===== ([^\n]+) \((\d+) bytes\) =====\n', logs[offset:])
        require(header is not None, 'Invalid byte-counted server log header')
        original = safe_name(header[1].decode('utf-8'))
        start, size = offset + header.end(), int(header[2])
        content = logs[start:start + size]
        require(len(content) == size and original not in sources, 'Truncated or duplicate server log')
        sources[original], locations[original] = content.decode('utf-8'), ('server-logs.log', original)
        offset = start + size
        if offset < len(logs):
            require(logs[offset:offset + 1] == b'\n', 'Invalid server log separator')
            offset += 1
    for name in ('summary.json', 'verification.json'):
        sources[name], locations[name] = payloads[name], (name, None)
    require(len(sources) == manifest['original_artifact_count'] == 368 and
            set(sources) == set(manifest['sources']), 'Original artifact coverage differs')
    for original, record in manifest['sources'].items():
        safe_name(original)
        equal([record['published_file'], record['entry']], list(locations[original]), original)
        require(record['format'] in ('json', 'jsonl', 'text'), f'{original}: invalid format')
        if record['format'] == 'text':
            require(digest(sources[original].encode()) == record['redacted_sha256'], f'{original}: log digest differs')
    checksums = sources['checksums.json']
    require(set(checksums) == set(sources) - {'checksums.json'}, 'Original checksum inventory differs')
    for original, value in checksums.items():
        equal(value, manifest['sources'][original]['sha256'], f'{original} original checksum')
    return sources, hashes, manifest


def format_prompt(prompt):
    return ('<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n'
            '<|im_start|>user\n' + prompt + '<|im_end|>\n<|im_start|>assistant\n')


def prompt_sequence(prompts, count, warmups):
    rng = random.Random(42)
    return {'measured': [{'request_id': i, 'prompt': format_prompt(
        rng.choice(prompts) + f'\nRequest tag: {rng.getrandbits(64):016x}')} for i in range(count)],
        'warmup': [{'request_id': -i - 1, 'prompt': format_prompt(prompts[i % 4] + f'\nWarmup tag: {i}')}
                   for i in range(warmups)]}


def request_map(rows, ids, label, fixed=True):
    require(isinstance(rows, list) and len(rows) == len(ids), f'{label}: request count differs')
    found = {}
    for row in rows:
        require(type(row.get('request_id')) is int and row['request_id'] not in found,
                f'{label}: missing or duplicate request ID')
        subset(row, {'success': True, 'status_code': 200, 'error': None}, label)
        require(type(row['prompt_tokens']) is int and row['prompt_tokens'] > 0 and
                type(row['output_tokens']) is int and 0 < row['output_tokens'] <= 64 and
                isinstance(row['text'], str) and row['text'].strip(), f'{label}: invalid streamed response')
        require(not fixed or row['output_tokens'] == 64, f'{label}: fixed output is not 64 tokens')
        ttft, e2e = (number(row[key], f'{label}.{key}') for key in ('ttft_s', 'e2e_s'))
        require(e2e >= ttft, f'{label}: E2E is below TTFT')
        tpot = row['tpot_s']
        if row['output_tokens'] > 1:
            number(tpot, f'{label}.tpot_s')
            equal(tpot, (e2e - ttft) / (row['output_tokens'] - 1), f'{label}.tpot_s', True)
        else:
            require(tpot is None, f'{label}: single-token TPOT must be null')
        require(isinstance(row['chunk_gaps_s'], list), f'{label}: invalid chunk gaps')
        for gap in row['chunk_gaps_s']:
            require(number(gap, f'{label}.chunk_gap') <= e2e - ttft + 1e-8, f'{label}: chunk gap exceeds generation time')
        require(sum(row['chunk_gaps_s']) <= e2e - ttft + 1e-8, f'{label}: chunk gaps exceed generation time')
        try:
            RequestResult(**row)
        except TypeError as error:
            raise StudyError(f'{label}: unexpected request fields') from error
        found[row['request_id']] = row
    require(set(found) == set(ids), f'{label}: request ID set differs')
    return found


def validate_server(sources, prefix, profile, lock):
    slots = 1 if profile == 'f16-serial' else 4
    quant = 'Q4_K_M' if profile == 'q4-batched' else 'F16'
    get = lambda name: sources[f'{prefix}/{name}.json']
    subset(get('observation'), {'total_slots': slots, 'context_per_slot': 2048,
           'offloaded_layers': 29, 'model_layers': 29, 'alias': 'inference-model', 'accelerator': 'Apple Metal'}, prefix)
    subset(get('cleanup'), {'owned_server_stopped': True, 'returncode': 0}, f'{prefix} cleanup')
    props, payload = get('props'), get('slots')
    subset(props, {'total_slots': slots, 'model_alias': 'inference-model',
                  'model_ftype': 'Q4_K - Medium' if quant == 'Q4_K_M' else 'F16'}, prefix)
    equal(props['default_generation_settings']['n_ctx'], 2048, f'{prefix} effective context')
    equal(props['default_generation_settings']['params']['seed'], 42, f'{prefix} observed seed')
    require(isinstance(payload, list) and len(payload) == slots, f'{prefix}: slots differ')
    for i, slot in enumerate(payload):
        subset(slot, {'id': i, 'n_ctx': 2048, 'is_processing': False}, f'{prefix} slot')
    models = [row for row in get('models')['data'] if row['id'] == 'inference-model']
    require(len(models) == 1, f'{prefix}: model alias missing or duplicated')
    subset(models[0]['meta'], {'n_ctx': 2048, 'ftype': props['model_ftype']}, f'{prefix} model metadata')
    argv = get('command')
    require(isinstance(argv, list) and all(isinstance(v, str) for v in argv) and
            len(set(v for v in argv if v.startswith('--'))) == sum(v.startswith('--') for v in argv),
            f'{prefix}: invalid or duplicate server flags')
    flags = {'--parallel': str(slots), '--ctx-size': str(2048 * slots), '--kv-unified-per-slot': '2048',
             '--threads': '4', '--threads-batch': '4', '--batch-size': '512', '--ubatch-size': '128',
             '--gpu-layers': 'all', '--fit': 'off', '--cache-ram': '0', '--seed': '42', '--host': '127.0.0.1',
             '--alias': 'inference-model'}
    for flag, value in flags.items():
        require(flag in argv and argv.index(flag) + 1 < len(argv) and argv[argv.index(flag) + 1] == value,
                f'{prefix}: server flag {flag} differs')
    batching = '--no-cont-batching' if slots == 1 else '--cont-batching'
    require(batching in argv and ('--cont-batching' if slots == 1 else '--no-cont-batching') not in argv and
            '--no-context-shift' in argv, f'{prefix}: batching/context flags differ')
    filename = 'qwen2.5-1.5b-instruct-q4_k_m.gguf' if quant == 'Q4_K_M' else lock['model']['filename']
    require(props['model_path'].endswith('/' + filename) and '--model' in argv and
            argv[argv.index('--model') + 1] == props['model_path'], f'{prefix}: served model path differs')
    log = sources[f'{prefix}/server.log']
    require(re.search(r'load_tensors:\s+offloaded 29/29 layers to GPU\b', log) and
            re.search(r'llama_prepare_model_devices:\s+using device (?:MTL\d+|Metal) \(', log) and
            re.search(r'load_tensors:\s+(?:MTL\d+|Metal)(?:_(?:Mapped|Private))?\s+model buffer size\s*=\s*[1-9]\d*(?:\.\d+)? MiB', log),
            f'{prefix}: log does not establish Metal offload')


def validate_case(sources, prefix, profile, concurrency, count, warmups, config, lock):
    raw = sources[prefix + '/raw.json']
    server = f'pilot/{profile}' if prefix.startswith('pilot/') else 'servers/' + prefix.split('/')[1].rsplit('-c', 1)[0]
    command = sources[server + '/command.json']
    port = command[command.index('--port') + 1]
    require(port.isdecimal() and 0 < int(port) <= 65535, f'{server}: invalid port')
    subset(raw, {'schema_version': 1, 'synthetic': False, 'label': prefix.split('/')[-1],
                 'backend': 'llama_cpp', 'model': 'inference-model', 'study_warmup_requests': warmups}, prefix)
    subset(raw['config'], {'base_url': f'http://127.0.0.1:{port}',
           'label': raw['label'], 'backend': 'llama_cpp', 'model': 'inference-model',
           'num_requests': count, 'concurrency': concurrency, 'max_tokens': 64, 'warmup_requests': 0,
           'timeout_s': config['budgets_s']['request'], 'seed': 42, 'ignore_eos': True,
           'ttft_slo_ms': 500.0, 'e2e_slo_ms': 5000.0,
           'comparison_group': 'day20-native-metal-fixed-output',
           'workload_sha256': sources['frozen-plan.json']['workload_sha256']}, prefix)
    slots, quant = (1 if profile == 'f16-serial' else 4), ('Q4_K_M' if profile == 'q4-batched' else 'F16')
    subset(raw['environment'], {'runtime_kind': 'native_metal', 'accelerator': 'Apple Metal',
           'model_id': lock['model']['id'], 'model_revision': lock['model']['revision'],
           'model_sha256': config['identities']['q4_sha256' if quant == 'Q4_K_M' else 'f16_sha256'],
           'runtime_commit': lock['runtime']['commit'], 'profile': profile, 'slots': slots,
           'quantization': quant, 'context_per_slot': 2048, 'cache_prompt': False,
           'sampler_seed': 42, 'prompt_selection_seed': 42, 'temperature': 0, 'context_shift': False}, prefix)
    measured = request_map(raw['requests'], range(count), prefix)
    warmed = request_map(sources[prefix + '/warmups.json'], range(-warmups, 0), prefix + ' warmups')
    journal = request_map(sources[prefix + '/requests.jsonl'], list(range(count)) + list(range(-warmups, 0)), prefix + ' journal')
    equal(journal, {**measured, **warmed}, f'{prefix} journal')
    equal(sources[prefix + '/prompts.json'], prompt_sequence(config['prompts'], count, warmups), f'{prefix} prompts')
    duration = number(raw['summary']['duration_s'], prefix + ' duration', True)
    require(duration + 1e-6 >= max(row['e2e_s'] for row in measured.values()) and
            duration * concurrency + 1e-6 >= sum(row['e2e_s'] for row in measured.values()),
            f'{prefix}: duration is inconsistent with closed-loop requests')
    recomputed = summarize([RequestResult(**row) for row in measured.values()], duration, 500.0, 5000.0)
    equal(raw['summary'], recomputed, f'{prefix} summary', True)
    return recomputed


def validate_study(input_dir: Path):
    try:
        return _validate_study(Path(input_dir))
    except StudyError:
        raise
    except (KeyError, TypeError, IndexError, AttributeError, UnicodeError, OSError, ValueError) as error:
        raise StudyError(f'Invalid study evidence: {error}') from error


def _validate_study(directory):
    sources, hashes, manifest = load_evidence(directory)
    verification, config, lock = (sources[name] for name in ('verification.json', 'study-config.json', 'runtime-lock.json'))
    require(verification['status'] == 'pass', 'Recorded study did not pass')
    started, finished = (datetime.fromisoformat(verification[key]) for key in ('started_at', 'finished_at'))
    require(started.tzinfo is not None and finished.tzinfo is not None and started < finished,
            'Recorded study timestamps are invalid')
    subset(config, {'schema_version': 1, 'repetitions': 3, 'concurrencies': [1, 2, 4],
           'request_candidates': [12, 24], 'pilot_requests': 4, 'pilot_warmups': 1,
           'warmup_requests': 4, 'max_tokens': 64, 'seed': 42}, 'study config')
    identities, prepared = config['identities'], sources['prepared.json']
    for key, value in identities.items():
        require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{40}' if key == 'runtime_commit' else r'[0-9a-f]{64}', value), 'Invalid recorded identity')
        equal(prepared[key], value, f'prepared {key}')
    equal(lock['runtime']['commit'], identities['runtime_commit'], 'runtime commit')
    equal(lock['model']['sha256'], identities['f16_sha256'], 'F16 parent hash')
    subset(prepared['quantization'], {'parent_sha256': identities['f16_sha256'], 'sha256': identities['q4_sha256'],
           'quantizer_sha256': identities['quantizer_sha256'], 'runtime_commit': identities['runtime_commit'],
           'quantization': 'Q4_K_M'}, 'Q4 derivation')
    subset(prepared, {'model_id': lock['model']['id'], 'model_revision': lock['model']['revision']}, 'model identity')
    equal(sources['source-files.json']['configs/local-runtime-lock.json'], identities['lock_sha256'], 'source lock hash')
    for name, value in sources['source-files.json'].items():
        safe_name(name)
        require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value), 'Invalid source hash')
    plan = sources['frozen-plan.json']
    count = plan['num_requests']
    require(type(count) is int and count in (12, 24), 'Invalid frozen request count')
    subset(plan, {'max_tokens': 64, 'ignore_eos': True, 'cache_prompt': False, 'temperature': 0,
           'prompt_selection_seed': 42, 'sampler_seed': 42, 'warmups_per_case': 4}, 'frozen plan')
    equal(plan['config_sha256'], manifest['sources']['study-config.json']['sha256'], 'frozen config hash')
    workload = sources['workload.jsonl']
    equal(workload, [{'prompt': p} for p in config['prompts']], 'workload prompts')
    workload_hash = digest(''.join(json.dumps(row) + '\n' for row in workload).encode())
    equal(plan['workload_sha256'], workload_hash, 'frozen workload hash')
    equal(workload_hash, manifest['sources']['workload.jsonl']['sha256'], 'workload source hash')
    order = [{'repeat': r + 1, 'profile': PROFILES[(p + r) % 3], 'concurrency': (1, 2, 4)[(c + r) % 3]}
             for r in range(3) for p in range(3) for c in range(3)]
    equal(plan['order'], order, 'frozen 27-case order')
    runs = []
    for design in order:
        r, p, c = design['repeat'], design['profile'], design['concurrency']
        prefix = f'comparisons/r{r}-{p}-c{c}'
        summary = validate_case(sources, prefix, p, c, count, 4, config, lock)
        runs.append({**design, 'summary': summary, 'artifact': prefix + '/raw.json'})
    equal(sources['progress.json'], runs, 'comparison progress', True)
    expected_raw = {row['artifact'] for row in runs}
    require({name for name in sources if name.startswith('comparisons/') and name.endswith('/raw.json')} == expected_raw,
            'Comparison case inventory differs from the 27-case grid')
    cells = []
    for profile in PROFILES:
        for concurrency in (1, 2, 4):
            group = [row['summary'] for row in sorted(runs, key=lambda row: row['repeat'])
                     if row['profile'] == profile and row['concurrency'] == concurrency]
            metrics = {}
            for name, path in METRICS.items():
                values = []
                for summary in group:
                    value = summary
                    for key in path:
                        value = value[key]
                    values.append(number(value, name))
                metrics[name] = {'values': values, 'median': median(values), 'min': min(values), 'max': max(values)}
            cells.append({'profile': profile, 'concurrency': concurrency, 'repetitions': 3, 'metrics': metrics})
    stored = sources['summary.json']
    require(isinstance(stored, list) and len(stored) == 9, 'Stored summary needs nine cells')
    stored_map = {(row['profile'], row['concurrency']): row for row in stored}
    require(len(stored_map) == 9, 'Duplicate summary cell')
    for cell in cells:
        old = stored_map[cell['profile'], cell['concurrency']]
        equal(old, {**cell, 'metrics': {name: cell['metrics'][name] for name in old['metrics']}}, 'stored aggregate', True)
        require(set(old['metrics']) == {'ttft_p50_ms', 'ttft_p95_ms', 'e2e_p50_ms', 'e2e_p95_ms',
                'output_tokens_per_second', 'error_rate'}, 'Stored aggregate metric set differs')
    pilot_rows = []
    server_count = 0
    for profile in PROFILES:
        for session in ('pilot', 'servers/r1', 'servers/r2', 'servers/r3'):
            prefix = f'pilot/{profile}' if session == 'pilot' else f'{session}-{profile}'
            validate_server(sources, prefix, profile, lock)
            server_count += 1
        for concurrency in (1, 4):
            summary = validate_case(sources, f'pilot/{profile}-c{concurrency}', profile, concurrency, 4, 1, config, lock)
            pilot_rows.append({'profile': profile, 'concurrency': concurrency, 'summary': summary})
    equal(sources['pilot.json'], pilot_rows, 'pilot summary', True)
    seen_ids, prompt_tokens = set(), {}
    for name, raw in sources.items():
        if not name.endswith('/raw.json') or not name.startswith(('comparisons/', 'pilot/')):
            continue
        run_id = raw['run_id']
        require(isinstance(run_id, str) and re.fullmatch(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', run_id)
                and run_id not in seen_ids, 'Missing or duplicate run ID')
        seen_ids.add(run_id)
        created = datetime.fromisoformat(raw['created_at'])
        require(created.tzinfo is not None and started <= created <= finished, 'Run timestamp is outside the recorded study')
        prefix = name.removesuffix('/raw.json')
        prompts = sources[prefix + '/prompts.json']
        by_id = {row['request_id']: row['prompt'] for rows in prompts.values() for row in rows}
        for row in raw['requests'] + sources[prefix + '/warmups.json']:
            prompt, tokens = by_id[row['request_id']], row['prompt_tokens']
            equal(tokens, prompt_tokens.setdefault(prompt, tokens), f'{prefix} shared prompt token count')
    policy = plan['answer_policy']
    subset(policy, {'max_tokens': 64, 'ignore_eos': False, 'cache_prompt': False, 'temperature': 0, 'sampler_seed': 42}, 'answer policy')
    tasks = policy['tasks']
    require(isinstance(tasks, list) and len(tasks) == 8 and all(isinstance(t, list) and len(t) == 2 and
            all(isinstance(v, str) and v for v in t) for t in tasks), 'Expected eight paired toy tasks')
    paired = [{'prompt': prompt, 'expected': expected} for prompt, expected in tasks]
    answer_counts = {}
    for profile in ('f16-batched', 'q4-batched'):
        result = sources[f'answers/{profile}/answers.json']
        subset(result, {key: policy[key] for key in ('max_tokens', 'ignore_eos', 'cache_prompt', 'temperature', 'sampler_seed')}, profile)
        rows = result['answers']
        require(len(rows) == 8, f'{profile}: expected eight answers')
        equal(sources[f'answers/{profile}/answers.jsonl'], rows, profile + ' answer journal')
        request_map([row['request'] for row in rows], range(8), profile + ' answers', fixed=False)
        for index, (row, task) in enumerate(zip(rows, tasks)):
            prompt, expected = task
            subset(row, {'prompt': prompt, 'formatted_prompt': format_prompt(prompt), 'expected': expected}, profile)
            tokens = row['request']['prompt_tokens']
            equal(tokens, prompt_tokens.setdefault(row['formatted_prompt'], tokens), profile + ' paired prompt token count')
            exact, ceiling = row['request']['text'].strip() == expected, row['request']['output_tokens'] >= 64
            equal(row['exact_match'], exact, profile + ' exact-match flag')
            equal(row['hit_token_ceiling'], ceiling, profile + ' token ceiling flag')
            paired[index][profile] = {'text': row['request']['text'], 'exact_match': exact, 'hit_token_ceiling': ceiling}
        answer_counts[profile] = {'count': 8, 'exact_matches': sum(row['exact_match'] for row in rows),
                                 'scope': 'Eight deterministic toy tasks; exact mismatches are results, not execution failures'}
    equal(sources['answer-summary.json'], answer_counts, 'answer summary')
    counts = {'comparison_cases': 27, 'comparison_measured_requests': 27 * count, 'comparison_warmups': 108,
              'pilot_cases': 6, 'pilot_measured_requests': 24, 'pilot_warmups': 6,
              'paired_answers': 16, 'server_sessions': server_count, 'source_artifacts': len(sources), 'published_files': 11}
    subset(verification['evidence'], {key: counts[key] for key in ('comparison_cases', 'comparison_measured_requests',
           'comparison_warmups', 'pilot_measured_requests', 'pilot_warmups')}, 'verification counts')
    subset(verification['evidence'], {'repetitions': 3, 'measured_requests_per_case': count, 'paired_answers': answer_counts}, 'verification')
    host = sources['host.json']
    subset(host, {'system': 'Darwin', 'machine': 'arm64', 'chip': 'Apple M4', 'memory': '16 GB'}, 'host')
    require("'Battery Power'" in host['power']['stdout'] and '74%; discharging' in host['power']['stdout'], 'Recorded power limitation differs')
    provenance = {'host': {key: host[key] for key in ('chip', 'memory', 'macos', 'python')},
                  'runtime_commit': identities['runtime_commit'], 'identities': identities,
                  'source_files': sources['source-files.json'], 'original_archive_sha256': manifest['original_archive_sha256'],
                  'published_commit': 'aed83343d50438d11d57a54fbd85e081cf01ca34'}
    validation = {'schema_version': 1, 'status': 'pass', 'counts': counts, 'file_sha256': hashes,
                  'provenance': provenance, 'paired_answers': answer_counts, 'limits': LIMITS,
                  'integrity_scope': 'Published bytes, complete source mapping, logs, request journals, controls and recomputed summaries. Original JSON source bytes are represented as parsed values; original archive hashes are recorded, not independently rehashed here.'}
    return {'cells': cells, 'runs': runs, 'answers': paired, 'validation': validation,
            'requests': {run['artifact']: sources[run['artifact']]['requests'] for run in runs}}


def render_charts(cells):
    panels = [('output_tokens_per_second', 'Output throughput · tokens/s'),
              ('ttft_p95_ms', 'Time to first token · p95 ms'), ('e2e_p95_ms', 'End-to-end latency · p95 ms')]
    colors = ('#2563a6', '#d36a15', '#13836c')
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 440" role="img" aria-labelledby="chart-title chart-desc">',
             '<title id="chart-title">Native Metal profile comparison</title>',
             '<desc id="chart-desc">Median of three run values at client concurrency one, two and four; whiskers show observed minimum and maximum.</desc>',
             '<rect width="1080" height="440" fill="#fff"/>', '<g font-family="system-ui,sans-serif" fill="#18202a">']
    for panel, (metric, title) in enumerate(panels):
        left, top, width, height = 60 + panel * 360, 65, 265, 245
        maximum = max(cell['metrics'][metric]['max'] for cell in cells) * 1.18
        y = lambda value: top + height - value / maximum * height
        parts.append(f'<text x="{left}" y="30" font-size="15" font-weight="600">{title}</text>')
        for step in range(5):
            value = maximum * step / 4
            parts.append(f'<path d="M{left} {y(value):.2f}h{width}" stroke="#e0e5e9"/><text x="{left - 7}" y="{y(value) + 4:.2f}" text-anchor="end" font-size="10">{value:.0f}</text>')
        for pi, profile in enumerate(PROFILES):
            points = []
            for ci, concurrency in enumerate((1, 2, 4)):
                x = left + 23 + ci * 104 + (pi - 1) * 5
                value = next(cell for cell in cells if cell['profile'] == profile and cell['concurrency'] == concurrency)['metrics'][metric]
                low, high, middle = y(value['min']), y(value['max']), y(value['median'])
                points.append(f'{x},{middle:.2f}')
                parts.append(f'<path d="M{x} {high:.2f}V{low:.2f}M{x - 4} {high:.2f}h8M{x - 4} {low:.2f}h8" stroke="{colors[pi]}" fill="none"/><circle cx="{x}" cy="{middle:.2f}" r="4" fill="{colors[pi]}"/><text x="{x}" y="{middle - 10 - pi * 11:.2f}" text-anchor="middle" fill="{colors[pi]}" font-size="10">{value["median"]:.1f}</text>')
            parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[pi]}" stroke-width="1.5"/>')
        for ci, concurrency in enumerate((1, 2, 4)):
            parts.append(f'<text x="{left + 23 + ci * 104}" y="335" font-size="12" text-anchor="middle">{concurrency}</text>')
        parts.append(f'<text x="{left + width / 2}" y="360" font-size="12" text-anchor="middle">Client concurrency</text>')
    for i, profile in enumerate(PROFILES):
        parts.append(f'<circle cx="{200 + i * 290}" cy="392" r="5" fill="{colors[i]}"/><text x="{212 + i * 290}" y="397" font-size="13">{profile}</text>')
    parts.append('<text x="540" y="430" text-anchor="middle" font-size="12">Medians of three run values; min/max whiskers are not confidence intervals.</text></g></svg>')
    return '\n'.join(parts) + '\n'


def render_html(model):
    cells, validation = model['cells'], model['validation']
    def table(headers, rows):
        return '<div class="scroll"><table><thead><tr>' + ''.join(f'<th>{escape(h)}</th>' for h in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{escape(str(v))}</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table></div>'
    rows = []
    for cell in cells:
        for metric, values in cell['metrics'].items():
            rows.append([cell['profile'], cell['concurrency'], metric, f'{values["median"]:.3f}',
                         f'{values["min"]:.3f} – {values["max"]:.3f}', ', '.join(f'{v:.3f}' for v in values['values'])])
    answer_rows = [[row['prompt'], row['expected'], row['f16-batched']['text'], row['q4-batched']['text'],
                    f'{row["f16-batched"]["exact_match"]} / {row["q4-batched"]["exact_match"]}'] for row in model['answers']]
    med = lambda profile: next(c for c in cells if c['profile'] == profile and c['concurrency'] == 4)['metrics']['output_tokens_per_second']['median']
    counts = validation['counts']
    provenance = json.dumps(validation['provenance'], indent=2, sort_keys=True)
    return f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Inference Lab · local Metal results</title>
<style>body{{max-width:1160px;margin:36px auto;padding:0 20px;font:16px/1.55 system-ui,sans-serif;color:#18202a;background:#fff}}h1{{line-height:1.2}}h2{{margin-top:36px}}.meta{{color:#4c5864}}svg{{width:100%;height:auto}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:9px 12px;border-bottom:1px solid #dfe5e9;text-align:left;vertical-align:top}}th{{background:#f0f4f7}}td{{white-space:pre-wrap}}pre{{overflow:auto;padding:16px;background:#f0f4f7;font-size:12px}}li{{margin:8px 0}}a{{color:#2563a6}}</style>
<h1>Local Metal results</h1>
<p class="meta">Qwen2.5-1.5B · Apple M4 / 16 GB · llama.cpp · Day 20 recorded measurements</p>
<p>Validated {counts['comparison_cases']} comparison runs, {counts['comparison_measured_requests']} measured requests, {counts['comparison_warmups']} warmups and {counts['paired_answers']} toy answers. This report recomputes saved evidence; it performs no inference.</p>
{render_charts(cells)}
<p>At client concurrency 4, the median output throughput ratio is {med('f16-batched') / med('f16-serial'):.2f}× for F16 batched / F16 serial and {med('q4-batched') / med('f16-batched'):.2f}× for Q4 batched / F16 batched. These compare configured profiles on this workload.</p>
<h2>Run-level results</h2><p>Each row shows a median, observed range and the three raw repetition values in repeat order. SLO goodput requires TTFT ≤ 500 ms and E2E ≤ 5000 ms. Throughput uses recorded batch wall-clock duration, including client and journaling overhead; per-request timing excludes journal writes. <a href="results.csv" download>Download results.csv</a></p>
<details><summary>All metrics and repetitions</summary>{table(['Profile', 'Concurrency', 'Metric', 'Median', 'Min–max', 'Repetitions 1, 2, 3'], rows)}</details>
<h2>Paired answers</h2><p>Case-sensitive text.strip() exact match; EOS allowed, 64-token ceiling, temperature 0, seed 42. Mismatches remain results.</p>
{table(['Prompt', 'Expected', 'F16 answer', 'Q4_K_M answer', 'Exact F16 / Q4'], answer_rows)}
<h2>Limits</h2><ul>{''.join('<li>' + escape(limit) + '</li>' for limit in validation['limits'])}</ul>
<h2>Recorded identities</h2><p>{escape(validation['integrity_scope'])} The manifest is unsigned and cannot authenticate its own contents.</p>
<pre>{escape(provenance)}</pre>
</html>
'''


def write_report(input_dir: Path, output_dir: Path):
    output_dir = Path(output_dir)
    require(not output_dir.exists() and not output_dir.is_symlink(), 'Output directory already exists; choose a fresh path')
    require(not output_dir.resolve().is_relative_to(Path(input_dir).resolve()), 'Output must be outside the evidence directory')
    model = validate_study(input_dir)
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer, lineterminator='\n')
    stats = ('median', 'min', 'max', 'repeat_1', 'repeat_2', 'repeat_3')
    writer.writerow(['profile', 'concurrency'] + [f'{metric}_{stat}' for metric in METRICS for stat in stats])
    for cell in model['cells']:
        row = [cell['profile'], cell['concurrency']]
        for metric, values in cell['metrics'].items():
            row.extend([values['median'], values['min'], values['max'], *values['values']])
        writer.writerow(row)
    rendered = {'report.html': render_html(model), 'charts.svg': render_charts(model['cells']),
                'results.csv': buffer.getvalue(), 'validation.json': json.dumps(model['validation'], indent=2, sort_keys=True, allow_nan=False) + '\n'}
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, content in rendered.items():
        (output_dir / name).write_text(content, encoding='utf-8')
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description='Validate saved Metal evidence and create an offline report.')
    parser.add_argument('input_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        write_report(args.input_dir, args.output_dir)
    except (StudyError, OSError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 2
    print(f'PASS: {args.output_dir / "report.html"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
