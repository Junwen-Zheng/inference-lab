#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import signal
import socket
from statistics import median
import subprocess
import sys
import threading
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
_spec = importlib.util.spec_from_file_location('day18_local', ROOT / 'scripts/local-inference.py')
local = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(local)
PROFILES = local.PROFILES
sha256, save_json, stop_owned = local.sha256, local.save_json, local.stop_owned


def validate_config(config):
    expected = {'schema_version': 1, 'repetitions': 3, 'concurrencies': [1, 2, 4],
                'request_candidates': [12, 24], 'pilot_requests': 4, 'pilot_warmups': 1,
                'warmup_requests': 4, 'max_tokens': 64, 'seed': 42}
    for key, value in expected.items():
        if type(config.get(key)) is not type(value) or config[key] != value:
            raise ValueError(f'Study setting {key} differs from the fixed design')
    for key, limit in {'overall': 900, 'startup': 120, 'case': 90, 'request': 20}.items():
        value = config.get('budgets_s', {}).get(key)
        if type(value) is not int or not 0 < value <= limit:
            raise ValueError(f'Invalid {key} time budget')
    if (not isinstance(config.get('prompts'), list) or len(config['prompts']) != 4
            or any(not isinstance(p, str) or not p.strip() for p in config['prompts'])):
        raise ValueError('The study needs four nonempty prompts')
    for key in ('runtime_commit', 'source_archive_sha256', 'lock_sha256', 'server_sha256',
                'quantizer_sha256', 'f16_sha256', 'q4_sha256'):
        value = config.get('identities', {}).get(key, '')
        if len(value) != (40 if key == 'runtime_commit' else 64) or any(c not in '0123456789abcdef' for c in value):
            raise ValueError(f'Invalid identity {key}')


def case_order(repetitions=3):
    if repetitions != 3:
        raise ValueError('Three repetitions are required')
    return [{'repeat': repeat + 1, 'profile': PROFILES[(p + repeat) % 3],
             'concurrency': (1, 2, 4)[(c + repeat) % 3]}
            for repeat in range(repetitions) for p in range(3) for c in range(3)]


def prompt_sequence(prompts, count, seed=42):
    rng = random.Random(seed)
    return [{'request_id': i, 'prompt': local.format_prompt(
        rng.choice(prompts) + f'\nRequest tag: {rng.getrandbits(64):016x}')}
        for i in range(count)]


def find_cache(root, explicit=None):
    candidates = [Path(explicit).expanduser()] if explicit else [root / '.cache/local-inference']
    if not explicit:
        for parent in (root.parent, root.parent.parent / 'outputs'):
            candidates.extend(path / '.cache/local-inference'
                              for path in sorted(parent.glob('DAY-18-LOCAL*'), reverse=True))
    for path in candidates:
        if all((path / name).is_file() for name in ('prepared.json', 'source.tar')):
            return path.resolve()
    raise RuntimeError('Keep DAY-18-LOCAL beside this folder or pass --cache /path/to/.cache/local-inference. '
                       'No download or build was attempted.')


def verify_cache(cache, runtime_lock, identities):
    local.validate_lock(runtime_lock)
    prepared = json.loads((cache / 'prepared.json').read_text())
    for key, expected in identities.items():
        if prepared.get(key) != expected:
            raise ValueError(f'Prepared identity differs from the verified Day 18 {key}')
    if (runtime_lock['runtime']['commit'] != identities['runtime_commit']
            or runtime_lock['model']['sha256'] != identities['f16_sha256']):
        raise ValueError('Runtime lock differs from the recorded model/runtime')
    files = {'source_archive_sha256': cache / 'source.tar',
             'server_sha256': cache / 'build/bin/llama-server',
             'quantizer_sha256': cache / 'build/bin/llama-quantize',
             'f16_sha256': cache / 'models' / runtime_lock['model']['filename'],
             'q4_sha256': cache / 'models/qwen2.5-1.5b-instruct-q4_k_m.gguf'}
    for key, path in files.items():
        print(f'Verifying cached {path.name}', flush=True)
        if sha256(path) != identities[key]:
            raise ValueError(f'Cached {path.name} failed the recorded SHA-256 check')
    if files['f16_sha256'].stat().st_size != runtime_lock['model']['bytes']:
        raise ValueError('F16 byte count differs from the official lock')
    quantization = json.loads((cache / 'models/quantization.json').read_text())
    for key, expected in {'parent_sha256': identities['f16_sha256'],
                          'sha256': identities['q4_sha256'],
                          'quantizer_sha256': identities['quantizer_sha256'],
                          'runtime_commit': identities['runtime_commit'], 'quantization': 'Q4_K_M'}.items():
        if quantization.get(key) != expected:
            raise ValueError(f'Q4 derivation record differs at {key}')
    return prepared


def validate_case(artifact, expected_count, max_tokens=64):
    summary = artifact.get('summary', {})
    requests = artifact.get('requests', [])
    if (summary.get('failed') != 0 or summary.get('successful') != expected_count
            or len(requests) != expected_count):
        raise ValueError('Study case contains failed or missing requests')
    if (any(type(r.get('request_id')) is not int for r in requests)
            or sorted(r['request_id'] for r in requests) != list(range(expected_count))):
        raise ValueError('Study case has missing or duplicate request IDs')
    for result in requests:
        if (result.get('success') is not True or result.get('output_tokens') != max_tokens
                or not result.get('text') or type(result.get('prompt_tokens')) is not int
                or result['prompt_tokens'] <= 0):
            raise ValueError('Fixed-output study requires exactly 64 output tokens and valid streamed text')
        for key in ('ttft_s', 'e2e_s'):
            value = result.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid streamed request timing {key}')
    duration = summary.get('duration_s')
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise ValueError('Study duration must be finite and positive')


def choose_request_count(pilot_summaries, remaining_s):
    timings = {}
    for row in pilot_summaries:
        profile, concurrency, summary = row['profile'], row['concurrency'], row['summary']
        duration = summary.get('duration_s', float('nan'))
        if (profile not in PROFILES or concurrency not in (1, 4) or (profile, concurrency) in timings
                or summary.get('failed') != 0 or summary.get('successful') != 4
                or type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0):
            raise ValueError('Pilot must contain six distinct successful finite measurements')
        timings[profile, concurrency] = duration / 4
    if len(timings) != 6 or not math.isfinite(remaining_s) or remaining_s <= 0:
        raise ValueError('Pilot is incomplete or the overall budget expired')
    available = remaining_s - 90
    for count in (24, 12):
        estimate = 0
        for profile in PROFILES:
            one, four = timings[profile, 1], timings[profile, 4]
            two = one if profile == 'f16-serial' else math.sqrt(one * four)
            warmup = 4 * (one if profile == 'f16-serial' else four)
            estimate += 3 * (count * (one + two + four) + 3 * warmup)
        estimate *= 1.10
        limit = min(600, available) if count == 24 else available
        if estimate <= limit:
            return count, {'estimated_comparison_s': estimate, 'available_comparison_s': limit,
                           'factor': 1.10, 'reload_cleanup_reserve_s': 90,
                           'c2_estimate': 'serial: c1; batched: geometric mean of c1 and c4'}
    raise RuntimeError('Pilot predicts the 12-request study will exceed its budget; diagnostics were saved')


def summarize_runs(records):
    if len(records) != 27:
        raise ValueError('All 27 comparison cases are required')
    seen, cells = set(), {}
    for row in records:
        key = row['repeat'], row['profile'], row['concurrency']
        if key in seen or key not in {(r['repeat'], r['profile'], r['concurrency']) for r in case_order()}:
            raise ValueError('Comparison cases contain a duplicate or unknown cell')
        seen.add(key)
        summary = row['summary']
        if summary.get('failed') != 0:
            raise ValueError('Failed cases cannot enter the completed summary')
        values = {'ttft_p50_ms': summary['ttft_ms']['p50'], 'ttft_p95_ms': summary['ttft_ms']['p95'],
                  'e2e_p50_ms': summary['e2e_ms']['p50'], 'e2e_p95_ms': summary['e2e_ms']['p95'],
                  'output_tokens_per_second': summary['output_tokens_per_second'],
                  'error_rate': summary['error_rate']}
        cell = cells.setdefault((row['profile'], row['concurrency']), {})
        for name, value in values.items():
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid run metric {name}')
            cell.setdefault(name, []).append(value)
    return [{'profile': profile, 'concurrency': concurrency, 'repetitions': 3,
             'metrics': {name: {'values': values, 'median': median(values), 'min': min(values), 'max': max(values)}
                         for name, values in metrics.items()}}
            for (profile, concurrency), metrics in cells.items()]


def capture_command(argv, timeout=10, env=None):
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                               env=env or local.clean_environment())
    return {'argv': list(map(str, argv)), 'returncode': completed.returncode,
            'stdout': completed.stdout, 'stderr': completed.stderr}


def check_day19_vm(resultdir):
    task = Path.home() / '.cache/inference-lab/day19'
    lima = Path.home() / '.il19'
    if not task.exists() and not lima.exists():
        save_json(resultdir / 'day19-vm.json', {'status': 'not_created'})
        return
    if not shutil.which('colima'):
        raise RuntimeError('Cannot confirm the existing Day 19 VM is stopped: colima is missing')
    env = local.clean_environment()
    for key in list(env):
        if key.startswith(('COLIMA_', 'DOCKER_')) or key == 'LIMA_HOME':
            del env[key]
    env.update(COLIMA_HOME=str(task / 'colima'), LIMA_HOME=str(lima))
    status = capture_command(['colima', '--profile', 'inference-lab-day19', 'status', '--json'], 20, env)
    save_json(resultdir / 'day19-vm.json', status)
    text = (status['stdout'] + status['stderr']).lower()
    if re.search(r'colima(?: \[profile=inference-lab-day19\])? is not running', text):
        return
    try:
        payload = json.loads(status['stdout'])
        state = str(payload.get('status', payload.get('Status', ''))).lower()
    except (ValueError, AttributeError):
        state = ''
    if state not in ('stopped', 'not running'):
        raise RuntimeError('Day 19 VM is active or its state is unknown. Stop that dedicated VM before this study.')


def host_metadata():
    info = capture_command(['system_profiler', 'SPHardwareDataType', '-json'], 15)
    if info['returncode'] != 0:
        raise RuntimeError('Could not read chip/memory metadata')
    hardware = json.loads(info['stdout'])['SPHardwareDataType'][0]
    power = capture_command(['pmset', '-g', 'batt'])
    power['stdout'] = re.sub(r'\(id=[^)]+\)', '(id=redacted)', power['stdout'])
    return {'system': platform.system(), 'machine': platform.machine(), 'macos': platform.mac_ver()[0],
            'python': platform.python_version(), 'chip': hardware.get('chip_type'),
            'memory': hardware.get('physical_memory'), 'processors': hardware.get('number_processors'),
            'power': power}


@contextmanager
def server(cache, directory, profile, config, runtime_lock, deadline):
    directory.mkdir(parents=True)
    model = cache / 'models' / (runtime_lock['model']['filename'] if profile['quantization'] == 'F16'
                                else 'qwen2.5-1.5b-instruct-q4_k_m.gguf')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    argv = local.server_command(cache / 'build/bin/llama-server', model, profile['slots'], port)
    argv += ['--seed', '42', '--no-context-shift']
    save_json(directory / 'command.json', argv)
    print(f"{profile['name']}: loading cached Metal model", flush=True)
    with (directory / 'server.log').open('wb') as log:
        process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, env=local.clean_environment())
        try:
            startup = min(deadline, time.monotonic() + config['budgets_s']['startup'])
            notice = time.monotonic() + 15
            while True:
                if process.poll() is not None:
                    raise RuntimeError('Owned model server exited during startup')
                if time.monotonic() >= startup:
                    raise TimeoutError('Model startup time budget exhausted')
                try:
                    if local.get_json(port, '/health').get('status') == 'ok':
                        break
                except (OSError, ValueError, local.http.client.HTTPException):
                    pass
                if time.monotonic() >= notice:
                    print(f"{profile['name']}: still loading (bounded startup)", flush=True)
                    notice += 15
                time.sleep(0.25)
            payloads = [local.get_json(port, path) for path in ('/props', '/slots', '/v1/models')]
            for name, payload in zip(('props', 'slots', 'models'), payloads):
                save_json(directory / f'{name}.json', payload)
            observed = local.validate_server_observation(*payloads,
                        (directory / 'server.log').read_text(errors='replace'), profile['slots'])
            if payloads[0].get('default_generation_settings', {}).get('params', {}).get('seed') != 42:
                raise ValueError('Observed server seed differs from 42')
            save_json(directory / 'observation.json', observed)
            yield process, port
        finally:
            stop_owned(process)
            save_json(directory / 'cleanup.json', {'owned_server_stopped': process.poll() is not None,
                                                   'returncode': process.returncode})


def run_case(process, port, directory, profile, concurrency, count, warmups,
             config, runtime_lock, deadline):
    from inference_lab.benchmark import DEFAULTS, run_benchmark
    from inference_lab.client import request_completion
    directory.mkdir(parents=True)
    save_json(directory / 'vm-stat-before.json', capture_command(['vm_stat']))
    save_json(directory / 'process-rss-before.json', capture_command(['ps', '-o', 'pid=,rss=', '-p', str(process.pid)]))
    save_json(directory / 'prompts.json', {'measured': prompt_sequence(config['prompts'], count, config['seed']),
              'warmup': [{'request_id': -i - 1, 'prompt': local.format_prompt(config['prompts'][i % 4] + f'\nWarmup tag: {i}')}
                         for i in range(warmups)]})
    expired, guard = threading.Event(), threading.Lock()
    limit = min(config['budgets_s']['case'], deadline - time.monotonic())
    if limit <= 0:
        raise TimeoutError('Overall study budget expired')
    def expire():
        expired.set()
        stop_owned(process)
    timer = threading.Timer(limit, expire)
    timer.daemon = True
    timer.start()
    completed, warmed = [], []
    def journal(result):
        value = asdict(result)
        with guard:
            with (directory / 'requests.jsonl').open('a') as stream:
                stream.write(json.dumps(value, allow_nan=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            completed.append(value)
            print(f"{directory.name}: completed {len(completed)}/{count + warmups}; "
                  f"{'OK' if result.success else result.error}", flush=True)
    try:
        def warm(i):
            result = request_completion(f'http://127.0.0.1:{port}', local.ALIAS,
                     local.format_prompt(config['prompts'][i % 4] + f'\nWarmup tag: {i}'),
                     config['max_tokens'], config['budgets_s']['request'], -i - 1, True, cache_prompt=False)
            journal(result)
            return asdict(result)
        with ThreadPoolExecutor(max_workers=min(warmups, profile['slots'])) as pool:
            warmed = list(pool.map(warm, range(warmups)))
        save_json(directory / 'warmups.json', warmed)
        if any(not r['success'] or r['output_tokens'] != 64 for r in warmed):
            raise ValueError('A fixed-output warmup failed')
        environment = {'runtime_kind': 'native_metal', 'accelerator': 'Apple Metal',
                       'model_id': runtime_lock['model']['id'], 'model_revision': runtime_lock['model']['revision'],
                       'model_sha256': config['identities']['f16_sha256' if profile['quantization'] == 'F16' else 'q4_sha256'],
                       'runtime_commit': runtime_lock['runtime']['commit'], 'profile': profile['name'],
                       'slots': profile['slots'], 'quantization': profile['quantization'],
                       'context_per_slot': 2048, 'cache_prompt': False, 'sampler_seed': 42,
                       'prompt_selection_seed': 42, 'temperature': 0, 'context_shift': False}
        artifact = run_benchmark({**DEFAULTS, 'base_url': f'http://127.0.0.1:{port}', 'model': local.ALIAS,
                     'backend': 'llama_cpp', 'label': directory.name, 'num_requests': count,
                     'concurrency': concurrency, 'max_tokens': 64, 'warmup_requests': 0,
                     'timeout_s': config['budgets_s']['request'], 'ignore_eos': True,
                     'seed': 42, 'workload': str(directory.parents[1] / 'workload.jsonl'),
                     'comparison_group': 'day20-native-metal-fixed-output'},
                     environment=environment, on_result=journal, prompt_formatter=local.format_prompt)
        artifact['study_warmup_requests'] = warmups
        save_json(directory / 'raw.json', artifact)
        validate_case(artifact, count)
        if expired.is_set() or process.poll() is not None:
            raise RuntimeError('Case watchdog expired or the owned server exited')
        return artifact['summary']
    finally:
        timer.cancel()
        timer.join(timeout=11)
        save_json(directory / 'vm-stat-after.json', capture_command(['vm_stat']))
        save_json(directory / 'process-rss-after.json', capture_command(['ps', '-o', 'pid=,rss=', '-p', str(process.pid)]))


ANSWER_TASKS = (
    ('Reply with only the integer: 7 + 8 =', '15'),
    ('Reply with only the integer: 9 * 6 =', '54'),
    ('Reply with only the integer: 18 - 11 =', '7'),
    ('Reply with only the integer: 24 / 3 =', '8'),
    ('Copy this word exactly and output nothing else: planet', 'planet'),
    ('Copy this word exactly and output nothing else: queue', 'queue'),
    ('Output only the uppercase form of this word: metal', 'METAL'),
    ('Output only the lowercase form of this word: TOKEN', 'token'),
)


def run_answers(process, port, directory, deadline, config):
    from inference_lab.client import request_completion
    directory.mkdir(parents=True)
    answers = []
    expired = threading.Event()
    remaining = min(90, deadline - time.monotonic())
    if remaining <= 0:
        raise TimeoutError('No time remains for the paired answer checks')
    def expire():
        expired.set()
        stop_owned(process)
    timer = threading.Timer(remaining, expire)
    timer.daemon = True
    timer.start()
    try:
        for request_id, (prompt, expected) in enumerate(ANSWER_TASKS):
            result = request_completion(f'http://127.0.0.1:{port}', local.ALIAS, local.format_prompt(prompt),
                                       64, config['budgets_s']['request'], request_id, False, cache_prompt=False)
            row = {'prompt': prompt, 'formatted_prompt': local.format_prompt(prompt), 'expected': expected,
                   'exact_match': result.text.strip() == expected,
                   'hit_token_ceiling': result.output_tokens is not None and result.output_tokens >= 64,
                   'request': asdict(result)}
            with (directory / 'answers.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            answers.append(row)
            save_json(directory / 'answers.json', {'max_tokens': 64, 'ignore_eos': False,
                      'temperature': 0, 'cache_prompt': False, 'sampler_seed': 42, 'answers': answers})
            print(f'{directory.name}: answer {request_id + 1}/8; '
                  f'{"OK" if result.success else result.error}; exact match={row["exact_match"]}', flush=True)
            if not result.success or expired.is_set() or process.poll() is not None:
                raise RuntimeError('Paired answer request failed; partial answers were retained')
    finally:
        timer.cancel()
        timer.join(timeout=11)
    return {'count': len(answers), 'exact_matches': sum(row['exact_match'] for row in answers),
            'scope': 'Eight deterministic toy tasks; exact mismatches are results, not execution failures'}


def export_results(directory):
    files = {str(p.relative_to(directory)): sha256(p) for p in sorted(directory.rglob('*'))
             if p.is_file() and p.name != 'checksums.json'}
    save_json(directory / 'checksums.json', files)
    archive = directory.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as output:
        for name in [*files, 'checksums.json']:
            output.write(directory / name, f'{directory.name}/{name}')
    return archive


def execute(cache, resultdir, config, runtime_lock):
    deadline = time.monotonic() + config['budgets_s']['overall']
    check_day19_vm(resultdir)
    save_json(resultdir / 'host.json', host_metadata())
    prepared = verify_cache(cache, runtime_lock, config['identities'])
    save_json(resultdir / 'runtime-lock.json', runtime_lock)
    save_json(resultdir / 'prepared.json', prepared)
    version = capture_command([str(cache / 'build/bin/llama-server'), '--version'], 10)
    save_json(resultdir / 'runtime-version.json', version)
    if version['returncode'] != 0 or config['identities']['runtime_commit'][:7] not in version['stdout'] + version['stderr']:
        raise ValueError('Cached server version differs from the locked runtime')
    workload = resultdir / 'workload.jsonl'
    workload.write_text(''.join(json.dumps({'prompt': p}) + '\n' for p in config['prompts']))
    save_json(resultdir / 'study-config.json', config)
    profiles = {p['name']: p for p in runtime_lock['profiles']}
    pilots = []
    for name in PROFILES:
        with server(cache, resultdir / 'pilot' / name, profiles[name], config, runtime_lock, deadline) as (process, port):
            for concurrency in (1, 4):
                case = resultdir / 'pilot' / f'{name}-c{concurrency}'
                summary = run_case(process, port, case, profiles[name], concurrency, 4, 1,
                                   config, runtime_lock, deadline)
                pilots.append({'profile': name, 'concurrency': concurrency, 'summary': summary})
                save_json(resultdir / 'pilot.json', pilots)
    count, estimate = choose_request_count(pilots, deadline - time.monotonic())
    plan = {'num_requests': count, 'order': case_order(), 'workload_sha256': sha256(workload),
            'config_sha256': sha256(resultdir / 'study-config.json'), 'pilot_decision': estimate,
            'max_tokens': 64, 'ignore_eos': True, 'cache_prompt': False, 'temperature': 0,
            'prompt_selection_seed': 42, 'sampler_seed': 42, 'warmups_per_case': 4,
            'answer_policy': {'tasks': list(ANSWER_TASKS), 'max_tokens': 64, 'ignore_eos': False,
                              'cache_prompt': False, 'temperature': 0, 'sampler_seed': 42},
            'scope': 'Closed-loop native Apple Metal study plus eight paired toy answer checks; no general quality or GPU Kubernetes claim'}
    save_json(resultdir / 'frozen-plan.json', plan)
    print(f'Pilot passed; frozen {count} measured requests per case, 27 comparison cases', flush=True)
    records, answers = [], {}
    order = case_order()
    for start in range(0, 27, 3):
        group = order[start:start + 3]
        name, repeat = group[0]['profile'], group[0]['repeat']
        with server(cache, resultdir / 'servers' / f'r{repeat}-{name}', profiles[name], config,
                    runtime_lock, deadline) as (process, port):
            for row in group:
                case = resultdir / 'comparisons' / f"r{repeat}-{name}-c{row['concurrency']}"
                summary = run_case(process, port, case, profiles[name], row['concurrency'], count, 4,
                                   config, runtime_lock, deadline)
                records.append({**row, 'summary': summary, 'artifact': str(case.relative_to(resultdir) / 'raw.json')})
                save_json(resultdir / 'progress.json', records)
            if repeat == 3 and name in ('f16-batched', 'q4-batched'):
                answers[name] = run_answers(process, port, resultdir / 'answers' / name, deadline, config)
                save_json(resultdir / 'answer-summary.json', answers)
    if len(answers) != 2:
        raise ValueError('Both paired answer profiles must complete')
    if time.monotonic() >= deadline:
        raise TimeoutError('Overall study budget expired')
    summary = summarize_runs(records)
    save_json(resultdir / 'summary.json', summary)
    lines = ['Native Apple Metal fixed-output study', '',
             'Run-level medians across three repetitions; warmups excluded. See raw.json for each repeat.',
             'Throughput includes client scheduling and fsynced journal work. RSS snapshots are process RSS, not GPU memory.',
             'Small-sample p95 is descriptive. No general quality, CUDA/AWQ or GPU Kubernetes conclusion.', '',
             'profile | client concurrency | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | output tokens/s']
    for cell in summary:
        m = cell['metrics']
        lines.append(f"{cell['profile']} | {cell['concurrency']} | {m['ttft_p50_ms']['median']:.2f} | "
                     f"{m['ttft_p95_ms']['median']:.2f} | {m['e2e_p50_ms']['median']:.2f} | "
                     f"{m['output_tokens_per_second']['median']:.2f}")
    lines += ['', 'Separate EOS-allowed toy answer checks (eight per profile):']
    lines += [f"{name}: {value['exact_matches']}/8 exact matches" for name, value in answers.items()]
    lines += ['Exact mismatches are recorded results; these tasks do not establish general quality parity.']
    (resultdir / 'summary.txt').write_text('\n'.join(lines) + '\n')
    return {'comparison_cases': 27, 'repetitions': 3, 'measured_requests_per_case': count,
            'comparison_measured_requests': 27 * count, 'comparison_warmups': 108,
            'pilot_measured_requests': 24, 'pilot_warmups': 6, 'paired_answers': answers, 'scope': plan['scope']}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Bounded cached-model native Metal comparison')
    parser.add_argument('action', choices=('plan', 'run'))
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--results', type=Path)
    args = parser.parse_args(argv)
    config = json.loads((ROOT / 'configs/local-study.json').read_text())
    validate_config(config)
    if args.action == 'plan':
        print(json.dumps({**config, 'order': case_order(), 'downloads': False, 'builds': False}, indent=2))
        return 0
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    resultdir = (args.results or ROOT / 'results' / f'day20-metal-study-{stamp}').resolve()
    resultdir.mkdir(parents=True, exist_ok=False)
    report = {'status': 'fail', 'started_at': datetime.now(timezone.utc).isoformat()}
    guard, code = None, 1
    old_handlers = {}
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f'Interrupted by signal {signum}')
    try:
        if platform.system() != 'Darwin' or platform.machine() != 'arm64':
            raise RuntimeError('Day 20 requires the existing Apple Silicon Mac')
        for signum in (signal.SIGINT, signal.SIGTERM):
            old_handlers[signum] = signal.signal(signum, interrupt)
        cache = find_cache(ROOT, args.cache)
        guard = (cache / '.lock').open('a')
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another Day 18/20 run is using the cached runtime') from None
        lockpath = ROOT / 'configs/local-runtime-lock.json'
        if sha256(lockpath) != config['identities']['lock_sha256']:
            raise ValueError('Runtime lock file differs from the successful Day 18 source')
        runtime_lock = json.loads(lockpath.read_text())
        save_json(resultdir / 'source-files.json', {str(p.relative_to(ROOT)): sha256(p) for p in
            [Path(__file__), ROOT / 'scripts/local-inference.py', ROOT / 'configs/local-study.json',
             lockpath, ROOT / 'src/inference_lab/benchmark.py', ROOT / 'src/inference_lab/client.py',
             ROOT / 'src/inference_lab/metrics.py']})
        report['evidence'] = execute(cache, resultdir, config, runtime_lock)
        report['status'], code = 'pass', 0
    except (Exception, KeyboardInterrupt) as error:
        report['error'] = f'{type(error).__name__}: {error}'
        print(report['error'], flush=True)
    finally:
        if guard is not None:
            guard.close()
        for signum, old in old_handlers.items():
            signal.signal(signum, old)
        report['finished_at'] = datetime.now(timezone.utc).isoformat()
        save_json(resultdir / 'verification.json', report)
        print(f"{report['status'].upper()}: {export_results(resultdir)}", flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
