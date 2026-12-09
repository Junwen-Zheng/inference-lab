import contextlib
import errno
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("local_kubernetes", ROOT / "scripts/local-kubernetes.py")
LOCAL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LOCAL)


class LocalKubernetesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def cache_fixture(self):
        cache = self.directory / "source-cache"
        (cache / "models").mkdir(parents=True)
        source, model = b"verified source archive fixture", b"verified Q4 weights fixture"
        (cache / "source.tar").write_bytes(source)
        model_path = cache / "models/model.gguf"
        model_path.write_bytes(model)
        lock = {"runtime_commit": "a" * 40,
                "source_archive_sha256": hashlib.sha256(source).hexdigest(),
                "model_filename": "model.gguf", "model_sha256": hashlib.sha256(model).hexdigest(),
                "model_bytes": len(model)}
        prepared = {"runtime_commit": lock["runtime_commit"],
                    "source_archive_sha256": lock["source_archive_sha256"],
                    "q4_sha256": lock["model_sha256"]}
        (cache / "prepared.json").write_text(json.dumps(prepared))
        return cache, model_path, lock, prepared

    def test_cache_verifies_bytes_and_recorded_provenance(self):
        cache, model, lock, prepared = self.cache_fixture()
        self.assertEqual(LOCAL.verify_cache(cache, lock), model)
        for field in prepared:
            with self.subTest(field=field):
                changed = {**prepared, field: "0" * 64}
                (cache / "prepared.json").write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, "metadata differs"):
                    LOCAL.verify_cache(cache, lock)
        (cache / "prepared.json").write_text(json.dumps(prepared))
        for path in (cache / "source.tar", model):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(original[:-1] + b"!")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    LOCAL.verify_cache(cache, lock)
                path.write_bytes(original)
        with self.assertRaisesRegex(ValueError, "file size"):
            LOCAL.verify_cache(cache, {**lock, "model_bytes": lock["model_bytes"] + 1})

    def test_model_staging_reuses_verified_weights_without_changing_source(self):
        _, model, lock, _ = self.cache_fixture()
        model.chmod(0o644)
        original = model.read_bytes()
        source_stat = model.stat()
        destination = LOCAL.stage_model(model, self.directory / "day19", lock["model_sha256"])
        self.assertEqual(destination.read_bytes(), original)
        self.assertEqual(destination.stat().st_ino, source_stat.st_ino)
        self.assertEqual(model.read_bytes(), original)
        self.assertEqual(model.stat().st_mtime_ns, source_stat.st_mtime_ns)
        with patch.object(LOCAL.os, "link") as link:
            self.assertEqual(LOCAL.stage_model(model, self.directory / "day19", lock["model_sha256"]),
                             destination)
        link.assert_not_called()

    def test_cross_filesystem_staging_copies_existing_weights_and_removes_partial(self):
        _, model, lock, _ = self.cache_fixture()
        model.chmod(0o644)
        original = model.read_bytes()
        source_stat = model.stat()
        with patch.object(LOCAL.os, "link", side_effect=OSError(errno.EXDEV, "cross-device link")), \
                contextlib.redirect_stdout(io.StringIO()):
            destination = LOCAL.stage_model(model, self.directory / "day19", lock["model_sha256"])
        self.assertEqual(destination.read_bytes(), original)
        self.assertNotEqual(destination.stat().st_ino, source_stat.st_ino)
        self.assertFalse(destination.with_suffix(".partial").exists())
        self.assertEqual(model.read_bytes(), original)
        self.assertEqual(model.stat().st_mtime_ns, source_stat.st_mtime_ns)

    def test_staging_rejects_tampered_cache_and_unsupported_mount_paths(self):
        _, model, lock, _ = self.cache_fixture()
        model.chmod(0o644)
        original = model.read_bytes()
        cache = self.directory / "day19"
        (cache / "models").mkdir(parents=True)
        cached = cache / "models" / model.name
        cached.write_bytes(b"corrupt cached model")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            LOCAL.stage_model(model, cache, lock["model_sha256"])
        self.assertEqual(cached.read_bytes(), b"corrupt cached model")
        self.assertEqual(model.read_bytes(), original)
        for name in ("space path", "tab\tpath", "colon:path"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "whitespace or colons"):
                LOCAL.stage_model(model, self.directory / name, lock["model_sha256"])
            self.assertFalse((self.directory / name).exists())

    def test_staging_does_not_hide_link_permission_errors_or_unreadable_weights(self):
        _, model, lock, _ = self.cache_fixture()
        model.chmod(0o644)
        with patch.object(LOCAL.os, "link", side_effect=PermissionError(errno.EACCES, "permission denied")), \
                patch.object(LOCAL.shutil, "copyfile") as copy:
            with self.assertRaises(PermissionError):
                LOCAL.stage_model(model, self.directory / "day19", lock["model_sha256"])
        copy.assert_not_called()
        model.chmod(0o600)
        with self.assertRaisesRegex(ValueError, "readable by the non-root container"):
            LOCAL.stage_model(model, self.directory / "day19", lock["model_sha256"])

    def test_environment_ignores_external_runtime_and_credentials(self):
        external = {"PATH": "/test/bin", "HOME": "/test/home", "DOCKER_HOST": "tcp://remote:2375",
                    "DOCKER_CONTEXT": "production", "DOCKER_CONFIG": "/external/docker",
                    "COLIMA_PROFILE": "production", "COLIMA_HOME": "/external/colima",
                    "LIMA_HOME": "/external/lima",
                    "KUBECONFIG": "/external/kubeconfig", "LLAMA_ARG_MODEL": "wrong.gguf",
                    "GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1", "INFERENCE_API_KEY": "secret"}
        with patch.dict(os.environ, external, clear=True):
            actual = LOCAL.task_environment(self.directory, home=self.directory / "home")
        for name in ("DOCKER_HOST", "DOCKER_CONTEXT", "COLIMA_PROFILE", "LLAMA_ARG_MODEL",
                     "GGML_CUDA_ENABLE_UNIFIED_MEMORY", "INFERENCE_API_KEY"):
            self.assertNotIn(name, actual)
        self.assertEqual(actual["LIMA_HOME"], str((self.directory / "home/.il19").resolve()))
        self.assertTrue(Path(actual["LIMA_HOME"]).is_dir())
        self.assertEqual(actual["DOCKER_CONFIG"], str(self.directory / "docker"))
        self.assertEqual(actual["COLIMA_HOME"], str(self.directory / "colima"))
        self.assertEqual(actual["KUBECONFIG"], str(self.directory / "kubeconfig"))
        self.assertEqual(actual["PATH"], "/test/bin")
        self.assertEqual(external["DOCKER_CONTEXT"], "production")
        self.assertTrue((self.directory / "colima").is_dir())
        self.assertTrue((self.directory / "docker").is_dir())

    def test_vm_socket_regression_matches_actual_failed_path(self):
        home = Path("/Users/junwenzheng")
        old = home / ".cache/inference-lab/day19/colima/_lima" / LOCAL.CONTEXT / "ssh.sock.1234567890123456"
        new = LOCAL.lima_home(home) / LOCAL.CONTEXT / "ssh.sock.1234567890123456"
        self.assertEqual(len(os.fsencode(old)), 111)
        self.assertEqual(len(os.fsencode(new)), 77)
        self.assertEqual(str(LOCAL.lima_home(home)), "/Users/junwenzheng/.il19")

    def test_vm_socket_limit_counts_utf8_bytes_and_rejects_104(self):
        tail = "/.il19/" + LOCAL.CONTEXT + "/ssh.sock.1234567890123456"
        for prefix in ("/", "/用户/"):
            budget = 103 - len(os.fsencode(prefix + tail))
            home = Path(prefix + "x" * budget)
            path = LOCAL.lima_home(home) / LOCAL.CONTEXT / "ssh.sock.1234567890123456"
            self.assertEqual(len(os.fsencode(path)), 103)
            with self.assertRaisesRegex(ValueError, "104 bytes"):
                LOCAL.lima_home(Path(str(home) + "x"))

    def test_vm_socket_guard_checks_symlink_target_length(self):
        home = self.directory / "short-home"
        home.mkdir()
        target = self.directory / ("long-target-" * 8)
        target.mkdir()
        (home / ".il19").symlink_to(target, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "VM socket path"):
            LOCAL.lima_home(home)

    def test_command_timeout_kills_only_owned_process_group_and_escalates(self):
        process = Mock(pid=4321)
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("fixture", 5), -9]
        with patch.object(LOCAL.time, "monotonic", side_effect=[0, 0, 0, 2]), \
                patch.object(LOCAL.subprocess, "Popen", return_value=process) as spawn, \
                patch.object(LOCAL.os, "killpg") as kill, contextlib.redirect_stdout(io.StringIO()):
            runner = LOCAL.Runner(self.directory, {"PATH": "/test"}, budget=1)
            with self.assertRaisesRegex(TimeoutError, "exceeded"):
                runner.run(["fixture", "argument with spaces"], "bounded", timeout=20)
        self.assertEqual(kill.call_args_list, [call(4321, signal.SIGTERM), call(4321, signal.SIGKILL)])
        self.assertEqual(spawn.call_args.args[0], ["fixture", "argument with spaces"])
        self.assertTrue(spawn.call_args.kwargs["start_new_session"])
        self.assertEqual(spawn.call_args.kwargs["env"], {"PATH": "/test"})
        command = json.loads((self.directory / "01-bounded.command.json").read_text())
        self.assertEqual(command["limit_s"], 1)

    def test_expired_overall_budget_prevents_new_work_but_allows_cleanup(self):
        with patch.object(LOCAL.time, "monotonic", return_value=0):
            runner = LOCAL.Runner(self.directory, {})
        runner.deadline = -1
        process = Mock()
        process.poll.return_value = 0
        process.wait.return_value = 0
        with patch.object(LOCAL.time, "monotonic", return_value=0), \
                patch.object(LOCAL.subprocess, "Popen", return_value=process) as spawn, \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(TimeoutError, "overall time budget"):
                runner.run(["never-start"], "work")
            spawn.assert_not_called()
            _, code = runner.run(["scoped-stop"], "stop", timeout=10, cleanup=True)
        self.assertEqual(code, 0)
        self.assertEqual(spawn.call_args.args[0], ["scoped-stop"])

    def test_workload_keeps_cpu_model_private_and_mount_read_only(self):
        workload, job = LOCAL.manifests("isolated-test", "local-test-image", "/models/q4.gguf")
        by_kind = {item["kind"]: item for item in workload["items"]}
        service = by_kind["Service"]["spec"]
        self.assertEqual(service["type"], "ClusterIP")
        self.assertNotIn("externalIPs", service)
        self.assertTrue(all("nodePort" not in port for port in service["ports"]))
        deployment = by_kind["Deployment"]["spec"]
        pod = deployment["template"]["spec"]
        server = pod["containers"][0]
        options = server["args"]
        for key, value in (("--gpu-layers", "0"), ("--device", "none"), ("--parallel", "1"),
                           ("--ctx-size", "2048"), ("--model", LOCAL.MODEL_PATH)):
            self.assertEqual(options[options.index(key) + 1], value)
        self.assertEqual(service["selector"], deployment["selector"]["matchLabels"])
        self.assertEqual(server["volumeMounts"], [{"name": "model", "mountPath": LOCAL.MODEL_PATH,
                                                   "readOnly": True}])
        self.assertEqual(pod["volumes"][0]["hostPath"], {"path": "/models/q4.gguf", "type": "File"})
        self.assertNotIn("hostNetwork", pod)
        self.assertTrue(all("hostPort" not in port for port in server["ports"]))
        self.assertFalse(pod["automountServiceAccountToken"])
        self.assertEqual(job["spec"]["backoffLimit"], 0)
        self.assertLessEqual(job["spec"]["activeDeadlineSeconds"], 150)
        client_pod = job["spec"]["template"]["spec"]
        self.assertEqual(client_pod["restartPolicy"], "Never")
        self.assertNotIn("volumes", client_pod)
        self.assertFalse(client_pod["automountServiceAccountToken"])
        for pod_spec in (pod, client_pod):
            self.assertTrue(pod_spec["securityContext"]["runAsNonRoot"])
            for container in pod_spec["containers"]:
                security = container["securityContext"]
                self.assertFalse(security["allowPrivilegeEscalation"])
                self.assertTrue(security["readOnlyRootFilesystem"])
                self.assertEqual(security["capabilities"]["drop"], ["ALL"])
                self.assertEqual(container["imagePullPolicy"], "Never")
                for resources in container["resources"].values():
                    self.assertEqual(set(resources), {"cpu", "memory"})

    def test_cpu_observation_requires_real_positive_weight_buffer_and_zero_offload(self):
        valid = "load_tensors: offloaded 0/29 layers to GPU\nload_tensors: CPU_Mapped model buffer size = 125.20 MiB\n"
        self.assertEqual(LOCAL.validate_cpu_log(valid), {"accelerator": "CPU", "offloaded_layers": 0,
                                                        "model_layers": 29})
        cpu_only = "load_tensors: CPU_Mapped model buffer size = 125.20 MiB\n"
        self.assertEqual(LOCAL.validate_cpu_log(cpu_only), {"accelerator": "CPU", "offloaded_layers": 0,
                                                           "model_layers": None})
        invalid = [valid.replace("0/29", "1/29"), valid.replace("0/29", "0/0"),
                   valid.replace("125.20", "0.00"), valid.replace("CPU_Mapped", "MTL0_Mapped"),
                   valid.replace("CPU_Mapped model", "CPU_Mapped KV"),
                   "load_tensors: offloaded 0/29 layers to GPU\n",
                   "CPU backend detected\n", valid + "load_tensors: offloaded 29/29 layers to GPU\n"]
        invalid.extend(cpu_only + f"load_tensors: {backend} model buffer size = 1.00 MiB\n"
                       for backend in ("CUDA0", "MTL0_Mapped", "Metal", "Vulkan0", "SYCL0", "OpenCL0"))
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(ValueError):
                LOCAL.validate_cpu_log(text)

    def run_main(self, *, cluster_error=None, stop_error=None, cache_error=None, namespace_error=None):
        root = self.directory / "project"
        root.mkdir()
        lock = {"scope": "fixture CPU smoke", "profile": "inference-lab-day19", "model_sha256": "f" * 64}
        for relative in ("configs/local-k8s.json", "scripts/local-kubernetes.py", "scripts/k8s-client.py",
                         "deploy/local-k8s/Dockerfile", "deploy/local-k8s/install-packages.sh", "src/inference_lab/client.py", "src/inference_lab/metrics.py"):
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(lock) if relative.endswith("local-k8s.json") else "fixture")
        runner = Mock()

        def command(argv, name, *args, **kwargs):
            if name == "stop-vm" and stop_error:
                raise RuntimeError(stop_error)
            if name == "cleanup-namespace" and namespace_error:
                raise RuntimeError(namespace_error)
            return "", 0

        runner.run.side_effect = command
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(LOCAL, "ROOT", root))
            stack.enter_context(patch.object(LOCAL, "__file__", str(root / "scripts/local-kubernetes.py")))
            stack.enter_context(patch.object(LOCAL.platform, "system", return_value="Darwin"))
            stack.enter_context(patch.object(LOCAL.platform, "machine", return_value="arm64"))
            stack.enter_context(patch.object(LOCAL.Path, "home", return_value=self.directory / "home"))
            stack.enter_context(patch.object(LOCAL, "Runner", return_value=runner))
            stack.enter_context(patch.object(LOCAL, "find_day18", return_value=self.directory / "day18"))
            verify_cache = stack.enter_context(patch.object(LOCAL, "verify_cache",
                                                   return_value=self.directory / "model.gguf"))
            if cache_error:
                verify_cache.side_effect = ValueError(cache_error)
            stack.enter_context(patch.object(LOCAL, "stage_model", return_value=self.directory / "staged/model.gguf"))
            stack.enter_context(patch.object(LOCAL.shutil, "disk_usage", return_value=SimpleNamespace(free=20 * 1024**3)))
            stack.enter_context(patch.object(LOCAL, "ensure_tools"))
            cluster = stack.enter_context(patch.object(LOCAL, "verify_cluster", return_value={"fixture": "observed"}))
            if cluster_error:
                cluster.side_effect = TimeoutError(cluster_error)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            code = LOCAL.main(["run"])
        resultdir = next(path for path in (root / "results").iterdir() if path.is_dir())
        report = json.loads((resultdir / "verification.json").read_text())
        with zipfile.ZipFile(resultdir.with_suffix(".zip")) as archive:
            self.assertIsNone(archive.testzip())
            archived = json.loads(archive.read(resultdir.name + "/verification.json"))
            self.assertEqual(archived, report)
        return code, report, runner

    def test_execution_failure_exports_evidence_and_stops_only_task_vm(self):
        code, report, runner = self.run_main(cluster_error="model startup timed out")
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "fail")
        self.assertIn("model startup timed out", report["error"])
        self.assertTrue(report["vm_stopped"])
        stops = [entry for entry in runner.run.call_args_list if entry.args[0][0] == "colima"]
        self.assertEqual([entry.args[0] for entry in stops],
                         [["colima", "--profile", "inference-lab-day19", "stop"]] * 2)
        cleanup = next(entry for entry in stops if entry.args[1] == "stop-vm")
        self.assertTrue(cleanup.kwargs["cleanup"])
        diagnostic = [entry for entry in runner.run.call_args_list if entry.args[1] == "final-client-log"]
        self.assertEqual(len(diagnostic), 1)
        self.assertIn(LOCAL.CONTEXT, diagnostic[0].args[0])

    def test_cleanup_failure_prevents_a_false_pass(self):
        code, report, _ = self.run_main(stop_error="owned VM did not stop")
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "fail")
        self.assertFalse(report["vm_stopped"])
        self.assertIn("owned VM did not stop", report["cleanup_error"])

    def test_namespace_cleanup_failure_prevents_pass_and_still_stops_vm(self):
        code, report, runner = self.run_main(namespace_error="namespace did not terminate")
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "fail")
        self.assertIn("namespace did not terminate", report["namespace_cleanup_error"])
        self.assertTrue(report["vm_stopped"])
        self.assertEqual(runner.run.call_args.args[1], "stop-vm")

    def test_invalid_cache_exports_failure_without_starting_or_stopping_vm(self):
        code, report, runner = self.run_main(cache_error="hash mismatch")
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "fail")
        self.assertIn("hash mismatch", report["error"])
        runner.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
