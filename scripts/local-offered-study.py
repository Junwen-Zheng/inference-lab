#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
_spec = importlib.util.spec_from_file_location('day20_study', ROOT / 'scripts/local-study.py')
study = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(study)
local, PROFILES = study.local, study.PROFILES
sha256, save_json, stop_owned = study.sha256, study.save_json, study.stop_owned
prompt_sequence = study.prompt_sequence
VERIFIED_IDENTITIES = json.loads((ROOT / 'configs/local-study.json').read_text())['identities']
from inference_lab import offered_load as offered
from inference_lab.client import request_completion
from inference_lab.metrics import RequestResult

GROUP = 'day25-native-metal-offered-output'


def validate_config(config):
    expected = {'schema_version': 1, 'repetitions': 3, 'rate_rps': [0.5, 1.0, 2.0],
                'window_s': 8, 'max_inflight': 4, 'warmup_requests': 4, 'max_tokens': 64, 'seed': 42}
    if not isinstance(config, dict) or set(config) != {*expected, 'budgets_s', 'identities', 'prompts'}:
        raise ValueError('Offered study configuration fields differ from the fixed design')
    for key, value in expected.items():
        if type(config[key]) is not type(value) or config[key] != value:
            raise ValueError(f'Offered study setting {key} differs from the fixed design')
    if any(type(rate) not in (int, float) for rate in config['rate_rps']):
        raise ValueError('Arrival rates must be numeric')
    limits = {'overall': 900, 'startup': 120, 'case': 50, 'request': 20}
    if not isinstance(config['budgets_s'], dict) or set(config['budgets_s']) != set(limits):
        raise ValueError('The four time budgets are required')
    for key, maximum in limits.items():
        value = config['budgets_s'][key]
        if type(value) is not int or not 0 < value <= maximum:
            raise ValueError(f'Invalid {key} time budget')
    if (not isinstance(config['prompts'], list) or len(config['prompts']) != 4
            or any(not isinstance(p, str) or not p.strip() for p in config['prompts'])):
        raise ValueError('Four nonempty prompts are required')
    identities = config['identities']
    required = ('runtime_commit', 'source_archive_sha256', 'lock_sha256', 'server_sha256',
                'quantizer_sha256', 'f16_sha256', 'q4_sha256')
    if not isinstance(identities, dict) or set(identities) != set(required):
        raise ValueError('The cached runtime/model identities are required')
    for key, value in identities.items():
        if (not isinstance(value, str) or len(value) != (40 if key == 'runtime_commit' else 64)
                or any(c not in '0123456789abcdef' for c in value)):
            raise ValueError(f'Invalid identity {key}')
    if identities != VERIFIED_IDENTITIES:
        raise ValueError('Identities differ from the verified Day 18/20 runtime and models')


def case_order(repetitions=3):
    if type(repetitions) is not int or repetitions != 3:
        raise ValueError('Three repetitions are required')
    return [{'repeat': r + 1, 'profile': PROFILES[(p + r) % 3],
             'rate_rps': (0.5, 1.0, 2.0)[(i + r) % 3]}
            for r in range(3) for p in range(3) for i in range(3)]


def build_plan(config):
    validate_config(config)
    return {'schema_version': 1, 'comparison_group': GROUP, 'order': case_order(),
            'window_s': config['window_s'], 'max_inflight': config['max_inflight'],
            'arrivals_per_rate': {str(rate): int(rate * config['window_s']) for rate in config['rate_rps']},
            'scheduled_arrivals': 252, 'warmups_per_case': 4, 'total_warmup_requests': 108, 'max_tokens': 64,
            'ignore_eos': True, 'cache_prompt': False, 'temperature': 0, 'seed': 42,
            'power_policy': 'record_observations; AC recommended, battery allowed',
            'downloads': False, 'builds': False, 'vm_start': False,
            'scope': 'Native Apple Metal offered-load measurements; separate from the closed-loop study. '
                     'No CUDA, AWQ or GPU Kubernetes claim.'}


def find_cache(root, explicit=None):
    if explicit:
        return study.find_cache(root, explicit)
    candidates, seen = [], set()
    for ancestor in [Path(root), *list(Path(root).parents)[:4]]:
        candidates.append(ancestor / '.cache/local-inference')
        for parent in (ancestor, ancestor / 'outputs'):
            candidates.extend(path / '.cache/local-inference'
                              for path in sorted(parent.glob('DAY-18-LOCAL*'), reverse=True) if path.is_dir())
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if all((resolved / name).is_file() for name in ('prepared.json', 'source.tar')):
            return resolved
    raise RuntimeError('Keep the original DAY-18-LOCAL folder nearby or pass --cache /path/to/.cache/local-inference. '
                       'No download or build was attempted.')


def capture_power():
    try:
        observation = study.capture_command(['pmset', '-g', 'batt'])
    except (OSError, subprocess.SubprocessError) as error:
        observation = {'argv': ['pmset', '-g', 'batt'], 'returncode': None,
                       'stdout': '', 'stderr': f'{type(error).__name__}: {error}'}
    observation['stdout'] = re.sub(r'\(id=[^)]+\)', '(id=redacted)', observation['stdout'])
    return observation


def host_metadata():
    info = study.capture_command(['system_profiler', 'SPHardwareDataType', '-json'], 15)
    if info['returncode'] != 0:
        raise RuntimeError('Could not read chip/memory metadata')
    hardware = json.loads(info['stdout'])['SPHardwareDataType'][0]
    return {'system': platform.system(), 'machine': platform.machine(), 'macos': platform.mac_ver()[0],
            'python': platform.python_version(), 'chip': hardware.get('chip_type'),
            'memory': hardware.get('physical_memory'), 'processors': hardware.get('number_processors'),
            'power': capture_power()}


def record_power(metadata, path):
    power = metadata.get('power', metadata)
    first = power.get('stdout', '').splitlines()
    source = 'unknown'
    if power.get('returncode') == 0 and first:
        if "Now drawing from 'AC Power'" in first[0]:
            source = 'ac'
        elif "Now drawing from 'Battery Power'" in first[0]:
            source = 'battery'
    save_json(path, {**metadata, 'power_source': source})
    return source


def environment_for(profile, config, runtime_lock):
    return {'runtime_kind': 'native_metal', 'accelerator': 'Apple Metal',
            'model_id': runtime_lock['model']['id'], 'model_revision': runtime_lock['model']['revision'],
            'model_sha256': config['identities']['f16_sha256' if profile['quantization'] == 'F16' else 'q4_sha256'],
            'runtime_commit': runtime_lock['runtime']['commit'], 'profile': profile['name'],
            'slots': profile['slots'], 'quantization': profile['quantization'], 'context_per_slot': 2048,
            'cache_prompt': False, 'sampler_seed': 42, 'prompt_selection_seed': 42,
            'temperature': 0, 'context_shift': False}


def validate_case(artifact, expected_count, profile=None, config=None):
    counts, summary = artifact.get('arrival_summary', {}), artifact.get('admitted_summary', {})
    arrivals, settings = artifact.get('arrivals', []), artifact.get('config', {})
    if (artifact.get('schema_kind') != 'offered_load' or artifact.get('synthetic') is not False
            or artifact.get('backend') != 'llama_cpp' or settings.get('comparison_group') != GROUP):
        raise ValueError('Case must contain real native offered-load results')
    names = ('successful', 'failed', 'scheduler_missed', 'client_inflight_rejected')
    if (any(type(counts.get(k)) is not int or counts[k] < 0 for k in (*names, 'scheduled', 'admitted'))
            or counts['scheduled'] != expected_count or sum(counts[k] for k in names) != expected_count
            or counts['admitted'] != counts['successful'] + counts['failed']
            or counts['successful'] == 0 or counts['failed'] != 0 or len(arrivals) != expected_count):
        raise ValueError('Case contains failed requests, no successes or inconsistent arrival accounting')
    if (any(type(row.get('request_id')) is not int for row in arrivals)
            or sorted(row['request_id'] for row in arrivals) != list(range(expected_count))):
        raise ValueError('Missing or duplicate arrival IDs')
    if (settings.get('max_tokens') != 64 or settings.get('ignore_eos') is not True
            or settings.get('warmup_requests') != 0 or settings.get('max_inflight') != 4
            or settings.get('num_requests') != expected_count):
        raise ValueError('Offered case differs from the fixed-output design')
    def finite(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0
    observed = {key: 0 for key in names}
    for row in arrivals:
        outcome = row.get('outcome')
        if outcome not in observed:
            raise ValueError('Unknown arrival outcome')
        observed[outcome] += 1
        if (not all(finite(row.get(k)) for k in ('scheduled_offset_s', 'decision_offset_s', 'decision_lateness_s'))
                or not math.isclose(row['scheduled_offset_s'], row['request_id'] / settings['rate_rps'])):
            raise ValueError('Invalid arrival schedule/timing')
        result = row.get('result')
        if outcome in ('scheduler_missed', 'client_inflight_rejected'):
            if result is not None or row.get('worker_started_offset_s') is not None:
                raise ValueError('A client drop cannot contain a server response')
            continue
        if (not isinstance(result, dict) or result.get('success') is not True or result.get('status_code') != 200
                or result.get('request_id') != row['request_id']
                or type(result.get('output_tokens')) is not int or result['output_tokens'] != 64
                or not isinstance(result.get('text'), str) or not result['text'].strip()
                or type(result.get('prompt_tokens')) is not int or result['prompt_tokens'] <= 0
                or not all(finite(result.get(k)) for k in ('ttft_s', 'e2e_s'))
                or result['e2e_s'] < result['ttft_s']):
            raise ValueError('Fixed-output inference requires HTTP 200, 64 tokens and valid streamed timings/text')
        if (not all(finite(row.get(k)) for k in ('worker_started_offset_s', 'completed_offset_s', 'lateness_s',
                                                'arrival_ttft_s', 'arrival_e2e_s'))
                or row['completed_offset_s'] < row['worker_started_offset_s']
                or not math.isclose(row['arrival_ttft_s'], row['lateness_s'] + result['ttft_s'], abs_tol=1e-7)
                or not math.isclose(row['arrival_e2e_s'], row['lateness_s'] + result['e2e_s'], abs_tol=1e-7)):
            raise ValueError('Invalid arrival-relative inference timings')
    if any(observed[key] != counts[key] for key in names):
        raise ValueError('Summary counts disagree with individual arrivals')
    if (not finite(counts.get('window_s')) or counts['window_s'] != 8 or not finite(counts.get('drain_s'))
            or not finite(summary.get('duration_s'))
            or not math.isclose(summary['duration_s'], counts['window_s'] + counts['drain_s'], abs_tol=1e-7)
            or summary.get('attempted') != counts['admitted'] or summary.get('failed') != 0):
        raise ValueError('Invalid measurement duration or admitted summary')
    offered.benchmark.validate_local_environment(artifact.get('environment'))
    if profile is not None and config is not None:
        environment = artifact['environment']
        for key, value in {'profile': profile['name'], 'slots': profile['slots'],
                           'quantization': profile['quantization'], 'runtime_commit': config['identities']['runtime_commit'],
                           'model_sha256': config['identities']['f16_sha256' if profile['quantization'] == 'F16' else 'q4_sha256']}.items():
            if environment.get(key) != value:
                raise ValueError(f'Observed case identity differs at {key}')
    return {'arrival_summary': counts, 'admitted_summary': summary}


def run_case(process, port, directory, profile, rate, config, runtime_lock, deadline):
    directory.mkdir(parents=True)
    count = int(rate * config['window_s'])
    measured = study.prompt_sequence(config['prompts'], count, config['seed'])
    warmups = [{'request_id': -i - 1, 'prompt': local.format_prompt(config['prompts'][i % 4] + f'\nWarmup tag: {i}')}
               for i in range(config['warmup_requests'])]
    save_json(directory / 'prompts.json', {'measured': measured, 'warmup': warmups})
    power_before = record_power(capture_power(), directory / 'power-before.json')
    limit = min(config['budgets_s']['case'], deadline - time.monotonic())
    if limit <= 0:
        raise TimeoutError('Overall study budget expired')
    expired, done, guard = threading.Event(), threading.Event(), threading.Lock()
    completed = []
    def expire():
        expired.set()
        stop_owned(process)
    def heartbeat():
        while not done.wait(15):
            with guard:
                print(f'{directory.name}: {len(completed)}/{count + len(warmups)} responses journaled; still running', flush=True)
    timer = threading.Timer(limit, expire)
    timer.daemon = True
    notices = threading.Thread(target=heartbeat, daemon=True)
    def journaled(*args, **kwargs):
        started = time.monotonic()
        try:
            result = request_completion(*args, **kwargs)
        except Exception as error:
            result = RequestResult(request_id=args[5], error=f'{type(error).__name__}: {error}',
                                   e2e_s=max(0, time.monotonic() - started))
        value = asdict(result)
        with guard:
            with (directory / 'requests.jsonl').open('a') as stream:
                stream.write(json.dumps(value, allow_nan=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            completed.append(value)
            print(f'{directory.name}: completed {len(completed)}/{count + len(warmups)}; '
                  f'{"OK" if result.success else result.error}', flush=True)
        return result
    timer.start()
    notices.start()
    try:
        def warm(row):
            return asdict(journaled(f'http://127.0.0.1:{port}', local.ALIAS, row['prompt'], 64,
                          config['budgets_s']['request'], row['request_id'], True, cache_prompt=False))
        with ThreadPoolExecutor(max_workers=min(len(warmups), profile['slots'])) as pool:
            warmed = list(pool.map(warm, warmups))
        save_json(directory / 'warmups.json', warmed)
        if any(not r['success'] or r['status_code'] != 200 or type(r['output_tokens']) is not int
               or r['output_tokens'] != 64 or not r['text'].strip() for r in warmed):
            raise ValueError('A fixed-output warmup failed')
        if expired.is_set() or process.poll() is not None:
            raise RuntimeError('Case watchdog expired or owned server exited during warmup')
        settings = {**offered.DEFAULTS, 'base_url': f'http://127.0.0.1:{port}', 'model': local.ALIAS,
                    'backend': 'llama_cpp', 'label': directory.name, 'num_requests': count,
                    'rate_rps': rate, 'max_inflight': config['max_inflight'], 'max_tokens': 64,
                    'warmup_requests': 0, 'timeout_s': config['budgets_s']['request'], 'ignore_eos': True,
                    'seed': 42, 'workload': str(directory.parents[1] / 'workload.jsonl'), 'comparison_group': GROUP}
        save_json(directory / 'case-config.json', settings)
        artifact = offered.run_offered_load(settings, environment=environment_for(profile, config, runtime_lock),
                                           request_fn=journaled, prompt_formatter=local.format_prompt)
        artifact['study_warmup_requests'] = len(warmups)
        save_json(directory / 'raw.json', artifact)
        validated = validate_case(artifact, count, profile, config)
        expected_ids = sorted([row['request_id'] for row in warmups]
                              + [row['request_id'] for row in artifact['arrivals'] if row['result'] is not None])
        if sorted(row['request_id'] for row in completed) != expected_ids:
            raise ValueError('Durable request journal differs from warmups and admitted responses')
        if expired.is_set() or process.poll() is not None:
            raise RuntimeError('Case watchdog expired or owned server exited')
    finally:
        done.set()
        timer.cancel()
        timer.join(timeout=11)
        notices.join(timeout=1)
        save_json(directory / 'journal-state.json', {'responses_journaled': len(completed),
                  'watchdog_expired': expired.is_set()})
        power_after = record_power(capture_power(), directory / 'power-after.json')
    validated['power_observations'] = {'before': power_before, 'after': power_after}
    artifact['power_observations'] = validated['power_observations']
    save_json(directory / 'raw.json', artifact)
    return validated


def execute(cache, resultdir, config, runtime_lock):
    validate_config(config)
    deadline = time.monotonic() + config['budgets_s']['overall']
    def remaining():
        if time.monotonic() >= deadline:
            raise TimeoutError('Overall study budget expired, including cache verification')
    save_json(resultdir / 'study-config.json', config)
    workload = resultdir / 'workload.jsonl'
    workload.write_text(''.join(json.dumps({'prompt': p}) + '\n' for p in config['prompts']))
    plan = {**build_plan(config), 'workload_sha256': sha256(workload),
            'config_sha256': sha256(resultdir / 'study-config.json'),
            'prompts_by_rate': {str(rate): study.prompt_sequence(config['prompts'], int(rate * 8), 42)
                                for rate in config['rate_rps']}}
    save_json(resultdir / 'frozen-plan.json', plan)
    study.check_day19_vm(resultdir)
    host = host_metadata()
    power_source = record_power(host, resultdir / 'host-before.json')
    print(f'Power source: {power_source}; AC recommended, battery operation allowed.', flush=True)
    if power_source != 'ac':
        print('Continuing with recorded power limitations; timings may vary with power and thermals.', flush=True)
    remaining()
    prepared = study.verify_cache(cache, runtime_lock, config['identities'])
    save_json(resultdir / 'prepared.json', prepared)
    save_json(resultdir / 'runtime-lock.json', runtime_lock)
    remaining()
    version = study.capture_command([str(cache / 'build/bin/llama-server'), '--version'], 10)
    save_json(resultdir / 'runtime-version.json', version)
    if version['returncode'] != 0 or config['identities']['runtime_commit'][:7] not in version['stdout'] + version['stderr']:
        raise ValueError('Cached server version differs from the locked runtime')
    profiles = {p['name']: p for p in runtime_lock['profiles']}
    records, order = [], case_order()
    for start in range(0, len(order), 3):
        remaining()
        group = order[start:start + 3]
        name, repeat = group[0]['profile'], group[0]['repeat']
        groupdir = resultdir / 'servers' / f'r{repeat}-{name}'
        groupdir.mkdir(parents=True)
        host = host_metadata()
        record_power(host, groupdir / 'host-before.json')
        try:
            with study.server(cache, groupdir / 'runtime', profiles[name], config, runtime_lock, deadline) as (process, port):
                for row in group:
                    remaining()
                    case = resultdir / 'comparisons' / f"r{repeat}-{name}-rps{row['rate_rps']:g}"
                    summary = run_case(process, port, case, profiles[name], row['rate_rps'], config, runtime_lock, deadline)
                    records.append({**row, **summary, 'artifact': str(case.relative_to(resultdir) / 'raw.json')})
                    save_json(resultdir / 'progress.json', records)
        finally:
            host = host_metadata()
            record_power(host, groupdir / 'host-after.json')
    remaining()
    host = host_metadata()
    record_power(host, resultdir / 'host-after.json')
    if len(records) != 27:
        raise ValueError('All 27 offered-load cases must complete')
    save_json(resultdir / 'summary.json', records)
    return {'comparison_cases': len(records), 'scheduled_arrivals': sum(r['arrival_summary']['scheduled'] for r in records),
            'warmups': 108, 'power_policy': plan['power_policy'],
            'power_sources_observed': sorted({json.loads(p.read_text())['power_source']
                                              for p in resultdir.rglob('power-*.json')}),
            'scope': plan['scope']}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Bounded cached-model native Metal offered-load study')
    parser.add_argument('action', choices=('plan', 'run'))
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--results', type=Path)
    args = parser.parse_args(argv)
    config = json.loads((ROOT / 'configs/local-offered-study.json').read_text())
    validate_config(config)
    if args.action == 'plan':
        print(json.dumps({**config, **build_plan(config)}, indent=2))
        return 0
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    resultdir = (args.results or ROOT / 'results' / f'day25-metal-offered-{stamp}').resolve()
    resultdir.mkdir(parents=True, exist_ok=False)
    report = {'status': 'fail', 'started_at': datetime.now(timezone.utc).isoformat()}
    guard, code, old_handlers = None, 1, {}
    def interrupt(signum, frame):
        if signum == signal.SIGALRM:
            raise TimeoutError('Overall study budget exhausted, including cache checks')
        raise KeyboardInterrupt(f'Interrupted by signal {signum}')
    try:
        if platform.system() != 'Darwin' or platform.machine() != 'arm64':
            raise RuntimeError('Day 25 requires the existing Apple Silicon Mac')
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
            old_handlers[signum] = signal.signal(signum, interrupt)
        signal.setitimer(signal.ITIMER_REAL, config['budgets_s']['overall'])
        cache = find_cache(ROOT, args.cache)
        guard = (cache / '.lock').open('a')
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another local study is using the cached runtime') from None
        lockpath = ROOT / 'configs/local-runtime-lock.json'
        if sha256(lockpath) != config['identities']['lock_sha256']:
            raise ValueError('Runtime lock differs from the verified Day 18 source')
        save_json(resultdir / 'source-files.json', {str(p.relative_to(ROOT)): sha256(p) for p in
                  [Path(__file__), ROOT / 'scripts/local-study.py', ROOT / 'scripts/local-inference.py',
                   ROOT / 'configs/local-offered-study.json', lockpath, ROOT / 'src/inference_lab/offered_load.py',
                   ROOT / 'configs/local-study.json',
                   ROOT / 'src/inference_lab/benchmark.py', ROOT / 'src/inference_lab/client.py', ROOT / 'src/inference_lab/metrics.py']})
        report['evidence'] = execute(cache, resultdir, config, json.loads(lockpath.read_text()))
        report['status'], code = 'pass', 0
    except (Exception, KeyboardInterrupt) as error:
        report['error'] = f'{type(error).__name__}: {error}'
        print(report['error'], flush=True)
    finally:
        if old_handlers:
            signal.setitimer(signal.ITIMER_REAL, 0)
        if guard is not None:
            guard.close()
        for signum, old in old_handlers.items():
            signal.signal(signum, old)
        report['finished_at'] = datetime.now(timezone.utc).isoformat()
        save_json(resultdir / 'verification.json', report)
        print(f"{report['status'].upper()}: {study.export_results(resultdir)}", flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
