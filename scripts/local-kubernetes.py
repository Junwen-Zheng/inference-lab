#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import errno
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CONTEXT = 'colima-inference-lab-day19'
MODEL_PATH = '/models/model.gguf'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def find_day18(root, explicit=None):
    if explicit:
        candidates = [Path(explicit).expanduser()]
    else:
        candidates = [root / '.cache/local-inference']
        for parent in (root.parent, root.parent.parent / 'outputs'):
            candidates.extend(path / '.cache/local-inference'
                              for path in sorted(parent.glob('DAY-18-LOCAL*'), reverse=True))
    for path in candidates:
        if all((path / name).is_file() for name in ('prepared.json', 'source.tar')):
            return path.resolve()
    raise RuntimeError('Day 18 cache not found. Keep the DAY-18-LOCAL folder beside this folder, '
                       'or pass --day18-cache /path/to/.cache/local-inference. No model was downloaded.')


def verify_cache(cache, lock):
    prepared = json.loads((cache / 'prepared.json').read_text())
    model = cache / 'models' / lock['model_filename']
    if (prepared.get('runtime_commit') != lock['runtime_commit']
            or prepared.get('source_archive_sha256') != lock['source_archive_sha256']
            or prepared.get('q4_sha256') != lock['model_sha256']):
        raise ValueError('Day 18 preparation metadata differs from the successful recorded run')
    for path, expected in ((cache / 'source.tar', lock['source_archive_sha256']),
                           (model, lock['model_sha256'])):
        if sha256(path) != expected:
            raise ValueError(f'Cached {path.name} failed SHA-256 verification')
    if model.stat().st_size != lock['model_bytes']:
        raise ValueError('Cached Q4 model has the wrong file size')
    return model


class Runner:
    def __init__(self, resultdir, env, budget=1800):
        self.resultdir, self.env = Path(resultdir), env
        self.deadline = time.monotonic() + budget
        self.number = 0

    def run(self, argv, name, timeout=60, check=True, cleanup=False):
        self.number += 1
        path = self.resultdir / f'{self.number:02d}-{name}.log'
        budget = timeout if cleanup else min(timeout, self.deadline - time.monotonic())
        if budget <= 0:
            raise TimeoutError('Day 19 exceeded the 30-minute overall time budget')
        save_json(path.with_suffix('.command.json'), {'argv': list(map(str, argv)), 'limit_s': budget})
        print(f'{name}: starting (limit {int(budget)}s)', flush=True)
        started = time.monotonic()
        with path.open('wb') as output:
            process = subprocess.Popen(list(map(str, argv)), stdout=output, stderr=subprocess.STDOUT,
                                       env=self.env, start_new_session=True)
            try:
                while True:
                    remaining = budget - (time.monotonic() - started)
                    if remaining <= 0:
                        raise TimeoutError(f'{name} exceeded {int(budget)}s; see {path.name}')
                    try:
                        code = process.wait(timeout=min(15, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        with path.open('rb') as tail:
                            tail.seek(max(0, path.stat().st_size - 1024))
                            lines = tail.read().decode(errors='replace').splitlines()[-1:]
                        print(f'{name}: {int(time.monotonic() - started)}s; '
                              f'{lines[0][-180:] if lines else "working"}', flush=True)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=5)
        text = path.read_text(errors='replace')
        if check and code:
            raise RuntimeError(f'{name} exited {code}: ' + '\n'.join(text.splitlines()[-6:]))
        return text, code

    def json(self, argv, name, timeout=60):
        return json.loads(self.run(argv, name, timeout)[0])


def lima_home(home):
    directory = (Path(home) / '.il19').resolve()
    socket_path = directory / CONTEXT / 'ssh.sock.1234567890123456'
    length = len(os.fsencode(socket_path))
    if length >= 104:
        raise ValueError(f'Day 19 VM socket path is {length} bytes; macOS requires fewer than 104')
    return directory


def task_environment(cache, home=None):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(('DOCKER_', 'COLIMA_', 'LLAMA_', 'GGML_', 'INFERENCE_API_KEY')) or key == 'LIMA_HOME':
            del env[key]
    vm_directory = lima_home(Path.home() if home is None else home)
    for directory in (cache / 'colima', cache / 'docker', vm_directory):
        directory.mkdir(parents=True, exist_ok=True)
    env.update(COLIMA_HOME=str(cache / 'colima'), DOCKER_CONFIG=str(cache / 'docker'),
               KUBECONFIG=str(cache / 'kubeconfig'), LIMA_HOME=str(vm_directory),
               HOMEBREW_NO_AUTO_UPDATE='1')
    return env


def ensure_tools(runner, cache, install):
    formulas = {'colima': 'colima', 'docker': 'docker', 'kubectl': 'kubernetes-cli'}
    missing = [formula for tool, formula in formulas.items() if not shutil.which(tool)]
    if not shutil.which('brew'):
        raise RuntimeError('Homebrew is required. Install it from https://brew.sh first.')
    prefix = runner.run(['brew', '--prefix'], 'brew-prefix', 20)[0].strip()
    plugins = Path(prefix) / 'lib/docker/cli-plugins'
    if not (plugins / 'docker-buildx').is_file():
        missing.append('docker-buildx')
    if missing:
        if not install:
            raise RuntimeError('Missing tools. Run: brew install ' + ' '.join(missing))
        runner.run(['brew', 'install', *missing], 'install-tools', 600)
    (cache / 'docker').mkdir(parents=True, exist_ok=True)
    save_json(cache / 'docker/config.json', {'cliPluginsExtraDirs': [str(plugins)]})
    for tool, args in (('colima', ['version']), ('docker', ['--version']),
                       ('kubectl', ['version', '--client', '-o', 'json'])):
        runner.run([tool, *args], f'{tool}-version', 20)


def stage_build(root, cache, source_cache):
    stage = cache / 'build-context'
    stage.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_cache / 'source.tar', stage / 'source.tar')
    for relative in ('deploy/local-k8s/Dockerfile', 'deploy/local-k8s/install-packages.sh',
                     'scripts/k8s-client.py',
                     'src/inference_lab/__init__.py', 'src/inference_lab/client.py',
                     'src/inference_lab/metrics.py'):
        destination = stage / ('Dockerfile' if relative.endswith('/Dockerfile') else relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, destination)
    return stage


def stage_model(model, cache, expected):
    directory = cache / 'models'
    if any(character.isspace() for character in str(directory)) or ':' in str(directory):
        raise ValueError('Colima needs a model mount path without whitespace or colons')
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / model.name
    if not destination.exists():
        try:
            os.link(model, destination)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            temporary = destination.with_suffix('.partial')
            print('Copying cached Q4 weights across filesystems; no download', flush=True)
            shutil.copyfile(model, temporary)
            temporary.replace(destination)
    if sha256(destination) != expected:
        raise ValueError('Day 19 model mount cache failed SHA-256 verification')
    if not destination.stat().st_mode & 0o004:
        raise ValueError('The cached model must be readable by the non-root container')
    return destination


def manifests(namespace, image, model_path):
    labels = {'app': 'day19-model'}
    security = {'runAsNonRoot': True, 'runAsUser': 1000, 'runAsGroup': 1000,
                'seccompProfile': {'type': 'RuntimeDefault'}}
    container_security = {'allowPrivilegeEscalation': False, 'readOnlyRootFilesystem': True,
                          'capabilities': {'drop': ['ALL']}}
    server = {'name': 'server', 'image': image, 'imagePullPolicy': 'Never',
              'command': ['/app/llama-server'],
              'args': ['--model', MODEL_PATH, '--alias', 'inference-model', '--host', '0.0.0.0',
                       '--port', '8000', '--parallel', '1', '--ctx-size', '2048',
                       '--kv-unified-per-slot', '2048', '--threads', '3', '--threads-batch', '3',
                       '--batch-size', '512', '--ubatch-size', '128', '--device', 'none',
                       '--gpu-layers', '0', '--fit', 'off', '--no-cont-batching', '--cache-ram', '0',
                       '--slots', '--no-webui', '--log-verbosity', '4'],
              'ports': [{'containerPort': 8000}],
              'resources': {'requests': {'cpu': '1', 'memory': '1Gi'},
                            'limits': {'cpu': '3', 'memory': '3Gi'}},
              'securityContext': container_security,
              'volumeMounts': [{'name': 'model', 'mountPath': MODEL_PATH, 'readOnly': True}],
              'startupProbe': {'httpGet': {'path': '/health', 'port': 8000},
                               'periodSeconds': 2, 'failureThreshold': 90, 'timeoutSeconds': 2},
              'readinessProbe': {'httpGet': {'path': '/health', 'port': 8000},
                                 'periodSeconds': 2, 'timeoutSeconds': 2}}
    metadata = lambda name: {'name': name, 'namespace': namespace}
    workload = [
        {'apiVersion': 'v1', 'kind': 'Namespace', 'metadata': {'name': namespace}},
        {'apiVersion': 'apps/v1', 'kind': 'Deployment', 'metadata': metadata('day19-model'),
         'spec': {'replicas': 1, 'selector': {'matchLabels': labels},
                  'template': {'metadata': {'labels': labels},
                               'spec': {'automountServiceAccountToken': False,
                                        'securityContext': security, 'containers': [server],
                                        'volumes': [{'name': 'model', 'hostPath': {
                                            'path': model_path, 'type': 'File'}}]}}}},
        {'apiVersion': 'v1', 'kind': 'Service', 'metadata': metadata('day19-model'),
         'spec': {'type': 'ClusterIP', 'selector': labels,
                  'ports': [{'port': 8000, 'targetPort': 8000}]}}
    ]
    client = {'apiVersion': 'batch/v1', 'kind': 'Job', 'metadata': metadata('day19-client'),
              'spec': {'backoffLimit': 0, 'activeDeadlineSeconds': 150,
                       'template': {'spec': {'restartPolicy': 'Never',
                                            'automountServiceAccountToken': False,
                                            'securityContext': security,
                                            'containers': [{'name': 'client', 'image': image,
                                                'imagePullPolicy': 'Never',
                                                'command': ['python3', '/app/scripts/k8s-client.py',
                                                            '--model-path', MODEL_PATH, '--timeout', '120'],
                                                'securityContext': container_security,
                                                'resources': {'requests': {'cpu': '100m', 'memory': '64Mi'},
                                                              'limits': {'cpu': '1', 'memory': '256Mi'}}}]}}}}
    return {'apiVersion': 'v1', 'kind': 'List', 'items': workload}, client


def validate_cpu_log(text):
    layers = re.findall(r'load_tensors:\s+offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU', text)
    buffers = re.findall(r'load_tensors:\s+CPU(?:_Mapped|_Repacked)?\s+model buffer size\s*=\s*([\d.]+)\s+MiB', text)
    if any(int(used) != 0 or int(total) <= 0 for used, total in layers):
        raise ValueError('Server log reports GPU offload')
    if not any(float(value) > 0 for value in buffers):
        raise ValueError('Server log does not expose a positive CPU model buffer')
    if re.search(r'load_tensors:\s+(?:CUDA|MTL|Metal|Vulkan|SYCL|OpenCL)\S*\s+model buffer size', text):
        raise ValueError('Server log exposes an accelerator model buffer')
    return {'accelerator': 'CPU', 'offloaded_layers': 0,
            'model_layers': int(layers[-1][1]) if layers else None}


def verify_cluster(runner, lock, model, cache, root, resultdir, namespace, source_cache):
    profile = lock['profile']
    colima = ['colima', '--profile', profile]
    docker = ['docker', '--context', CONTEXT]
    kubectl = ['kubectl', '--context', CONTEXT, '--request-timeout=200s']
    runner.run([*colima, 'start', '--template=false', '--activate=false', '--ssh-config=false',
                '--runtime', 'docker', '--kubernetes', '--arch', 'aarch64', '--vm-type', 'vz',
                '--mount-type', 'virtiofs', '--cpus', '4', '--memory', '6', '--disk', '20',
                '--mount', f'{model.parent}:/models'], 'start-kubernetes', 420)
    runner.run([*kubectl, 'wait', '--for=condition=Ready', 'node', '--all', '--timeout=90s'],
               'wait-node', 100)
    nodes = runner.json([*kubectl, 'get', 'nodes', '-o', 'json'], 'nodes')
    if (len(nodes.get('items', [])) != 1 or
            nodes['items'][0]['status']['nodeInfo']['architecture'] != 'arm64' or
            nodes['items'][0]['status']['nodeInfo']['operatingSystem'] != 'linux'):
        raise ValueError('Expected one Linux ARM64 node in the dedicated local cluster')
    guest_model = '/models/' + lock['model_filename']
    digest = runner.run([*colima, 'ssh', '--', 'sha256sum', guest_model], 'vm-model-hash', 60)[0].split()[0]
    if digest != lock['model_sha256']:
        raise ValueError('Read-only VM model mount failed SHA-256 verification')
    runner.run([*docker, 'pull', '--platform', 'linux/arm64', lock['base_image']], 'pull-base', 180)
    base = runner.json([*docker, 'image', 'inspect', lock['base_image']], 'base-image')[0]
    base_digest = base['RepoDigests'][0]
    stage = stage_build(root, cache, source_cache)
    image_tag = 'inference-lab-day19:cpu-' + sha256(stage / 'scripts/k8s-client.py')[:12]
    runner.run([*docker, 'buildx', 'build', '--load', '--platform', 'linux/arm64',
                '--build-arg', f'BASE_IMAGE={base_digest}', '--tag', image_tag, stage], 'build-image', 720)
    image = runner.json([*docker, 'image', 'inspect', image_tag], 'built-image')[0]
    if image.get('Architecture') != 'arm64' or image.get('Os') != 'linux':
        raise ValueError('Built image is not Linux ARM64')
    version = runner.run([*docker, 'run', '--rm', '--network', 'none', image_tag,
                          '/app/llama-server', '--version'], 'server-version', 30)[0]
    if lock['runtime_commit'][:7] not in version:
        raise ValueError('Container server does not report the locked source revision')
    workload, job = manifests(namespace, image_tag, guest_model)
    save_json(resultdir / 'workload.json', workload)
    save_json(resultdir / 'client-job.json', job)
    runner.run([*kubectl, 'apply', '-f', resultdir / 'workload.json'], 'deploy-model')
    runner.run([*kubectl, '-n', namespace, 'rollout', 'status', 'deployment/day19-model', '--timeout=180s'],
               'wait-model', 190)
    pods = runner.json([*kubectl, '-n', namespace, 'get', 'pods', '-l', 'app=day19-model', '-o', 'json'], 'server-pods')
    pod = pods['items'][0]
    statuses = pod['status'].get('containerStatuses', [])
    if len(statuses) != 1 or not statuses[0].get('ready') or statuses[0].get('restartCount') != 0:
        raise ValueError('Server container is not Ready without restarts')
    actual_id = statuses[0].get('imageID', '')
    container_id = statuses[0].get('containerID', '')
    if not re.fullmatch(r'docker://[a-f0-9]{64}', container_id):
        raise ValueError('Expected the dedicated Docker-backed Kubernetes runtime')
    container = runner.json([*docker, 'container', 'inspect', container_id.split('://')[1]],
                            'running-container')[0]
    if container.get('Image') != image['Id']:
        raise ValueError('Running Pod container image differs from the built image')
    serverlog = runner.run([*kubectl, '-n', namespace, 'logs', pod['metadata']['name']], 'server-log')[0]
    cpu = validate_cpu_log(serverlog)
    service = runner.json([*kubectl, '-n', namespace, 'get', 'service', 'day19-model', '-o', 'json'], 'service')
    if service['spec']['type'] != 'ClusterIP' or not service['spec'].get('clusterIP'):
        raise ValueError('Expected a ClusterIP Service')
    runner.json([*kubectl, '-n', namespace, 'get', 'endpointslices', '-l',
                 'kubernetes.io/service-name=day19-model', '-o', 'json'], 'service-endpoints')
    runner.run([*kubectl, 'apply', '-f', resultdir / 'client-job.json'], 'start-client')
    deadline = min(runner.deadline, time.monotonic() + 160)
    while True:
        status = runner.json([*kubectl, '-n', namespace, 'get', 'job', 'day19-client', '-o', 'json'], 'client-status')['status']
        if status.get('failed'):
            raise RuntimeError('In-cluster client failed; see client-log in diagnostics')
        if status.get('succeeded') == 1:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError('In-cluster client exceeded 160 seconds')
        time.sleep(2)
    report = json.loads(runner.run([*kubectl, '-n', namespace, 'logs', 'job/day19-client'], 'client-log')[0])
    save_json(resultdir / 'client-result.json', report)
    if report.get('status') != 'pass' or len(report.get('requests', [])) != 2:
        raise ValueError('Two valid in-cluster streamed completions were not observed')
    return {'namespace': namespace, 'model_sha256': digest, 'source_archive_sha256': lock['source_archive_sha256'],
            'runtime_commit': lock['runtime_commit'], 'base_image_digest': base_digest,
            'image_tag': image_tag, 'image_id': image['Id'], 'pod_image_id': actual_id,
            'service_type': 'ClusterIP', 'successful_requests': 2, 'cpu_observation': cpu,
            'scope': lock['scope']}


def export_results(resultdir):
    archive = resultdir.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as output:
        for path in sorted(resultdir.rglob('*')):
            if path.is_file():
                output.write(path, str(path.relative_to(resultdir.parent)))
    return archive


def main(argv=None):
    parser = argparse.ArgumentParser(description='Day 19: local CPU Kubernetes verification')
    parser.add_argument('action', choices=('plan', 'run'))
    parser.add_argument('--day18-cache', type=Path)
    parser.add_argument('--install-tools', action='store_true')
    args = parser.parse_args(argv)
    lock = json.loads((ROOT / 'configs/local-k8s.json').read_text())
    if args.action == 'plan':
        print(json.dumps(lock, indent=2))
        return 0
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        parser.error('Day 19 requires an Apple Silicon Mac with macOS 13+')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    resultdir = ROOT / 'results' / f'day19-kubernetes-{stamp}'
    resultdir.mkdir(parents=True)
    cache = Path.home() / '.cache/inference-lab/day19'
    cache.mkdir(parents=True, exist_ok=True)
    report = {'status': 'fail', 'started_at': datetime.now(timezone.utc).isoformat(), 'scope': lock['scope']}
    runner = Runner(resultdir, task_environment(cache))
    namespace = 'day19-' + stamp.lower()
    vm_attempted = False
    with (cache / 'run.lock').open('w') as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            source_cache = find_day18(ROOT, args.day18_cache)
            print('Checking existing Day 18 source and Q4 model; no weight download', flush=True)
            model = verify_cache(source_cache, lock)
            save_json(resultdir / 'lock.json', lock)
            save_json(resultdir / 'source-files.json', {str(path.relative_to(ROOT)): sha256(path)
                      for path in [Path(__file__), ROOT / 'scripts/k8s-client.py',
                                   ROOT / 'deploy/local-k8s/Dockerfile', ROOT / 'deploy/local-k8s/install-packages.sh',
                                   ROOT / 'src/inference_lab/client.py', ROOT / 'src/inference_lab/metrics.py']})
            if shutil.disk_usage(cache).free < 12 * 1024 ** 3:
                raise RuntimeError('At least 12 GiB free disk is required for the VM and image build')
            model = stage_model(model, cache, lock['model_sha256'])
            ensure_tools(runner, cache, args.install_tools)
            # Only this task-specific Colima home/profile can be stopped or changed.
            vm_attempted = True
            runner.run(['colima', '--profile', lock['profile'], 'stop'], 'stop-prior-session', 60, check=False)
            report['observation'] = verify_cluster(runner, lock, model, cache, ROOT, resultdir, namespace, source_cache)
            report['status'] = 'pass'
        except (OSError, ValueError, KeyError, IndexError, RuntimeError, TimeoutError, KeyboardInterrupt) as error:
            report['error'] = f'{type(error).__name__}: {error}'
            print(report['error'], flush=True)
        finally:
            if vm_attempted:
                kubectl = ['kubectl', '--context', CONTEXT, '--request-timeout=35s', '-n', namespace]
                for arguments, name in ((['get', 'pods', '-o', 'json'], 'final-pods'),
                                        (['get', 'events', '-o', 'json'], 'events'),
                                        (['logs', 'deployment/day19-model', '--tail=150'], 'final-server-log'),
                                        (['logs', 'job/day19-client', '--tail=20'], 'final-client-log')):
                    try:
                        runner.run([*kubectl, *arguments], name, 10, check=False, cleanup=True)
                    except (OSError, RuntimeError, TimeoutError):
                        pass
                try:
                    runner.run([*kubectl, 'delete', 'namespace', namespace, '--ignore-not-found=true',
                                '--wait=true', '--timeout=30s'], 'cleanup-namespace', 40, cleanup=True)
                except (OSError, RuntimeError, TimeoutError) as error:
                    report.update(status='fail', namespace_cleanup_error=str(error))
                try:
                    runner.run(['colima', '--profile', lock['profile'], 'stop'], 'stop-vm', 60, cleanup=True)
                    report['vm_stopped'] = True
                except (OSError, RuntimeError, TimeoutError) as error:
                    report.update(status='fail', vm_stopped=False, cleanup_error=str(error))
            report['finished_at'] = datetime.now(timezone.utc).isoformat()
            save_json(resultdir / 'verification.json', report)
            archive = export_results(resultdir)
            print(f'{report["status"].upper()}: {archive}', flush=True)
    return 0 if report['status'] == 'pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
