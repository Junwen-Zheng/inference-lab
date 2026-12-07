import ast
import dataclasses
import hashlib
import io
import json
from pathlib import Path
import signal
import subprocess
import tempfile
import threading
from types import ModuleType, SimpleNamespace
import unittest
import zipfile
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/day18_colab.ipynb"
SOURCE_COMMIT = "cf9905540aa252f35149976c1aed171458e50b1a"
FP16_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
AWQ_REVISION = "3ecffa0ceb27851800f45519bab9c457a04405e1"


def read_notebook():
    return json.loads(NOTEBOOK.read_text())


def code_cells():
    return [cell for cell in read_notebook()["cells"] if cell["cell_type"] == "code"]


def load_campaign():
    cells = [cell for cell in code_cells() if "campaign" in cell.get("metadata", {}).get("tags", [])]
    if len(cells) != 1:
        raise AssertionError("one campaign cell is required")
    module = ModuleType("colab_campaign_test")
    exec(compile("".join(cells[0]["source"]), str(NOTEBOOK), "exec"), module.__dict__)
    return module


def load_setup_command(directory):
    cells = [cell for cell in code_cells() if "setup" in cell.get("metadata", {}).get("tags", [])]
    if len(cells) != 1:
        raise AssertionError("one setup cell is required")
    tree = ast.parse("".join(cells[0]["source"]))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "setup_command"]
    if len(functions) != 1:
        raise AssertionError("one setup_command function is required")
    module = ModuleType("colab_setup_test")
    module.SETUP_DIR = directory
    module.signal = signal
    module.os = SimpleNamespace(killpg=Mock())
    module.subprocess = SimpleNamespace(Popen=Mock(), STDOUT=subprocess.STDOUT,
                                        TimeoutExpired=subprocess.TimeoutExpired)
    module.time = SimpleNamespace(monotonic=Mock(return_value=0))
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(NOTEBOOK), "exec"), module.__dict__)
    return module


def load_client_hooks(campaign, progress):
    tree = ast.parse(campaign.CLIENT_RUNNER)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    module = ModuleType("colab_client_test")
    module.__dict__.update(json=json, dataclasses=dataclasses, Path=Path,
                           options=SimpleNamespace(progress=progress), lock=threading.RLock(),
                           active={}, announced=set(), time=SimpleNamespace(monotonic=lambda: 100, sleep=Mock()),
                           request_completion=Mock(), run_benchmark=Mock(), write_json=Mock())
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(NOTEBOOK), "exec"), module.__dict__)
    return module


class ColabNotebookTests(unittest.TestCase):
    def test_saved_notebook_has_no_execution_results(self):
        notebook = read_notebook()
        self.assertEqual(notebook["nbformat"], 4)
        self.assertTrue(code_cells())
        for cell in code_cells():
            with self.subTest(cell=cell.get("id")):
                self.assertIsNone(cell.get("execution_count"))
                self.assertEqual(cell.get("outputs"), [])

    def test_code_cells_compile_without_notebook_magics(self):
        for index, cell in enumerate(code_cells()):
            with self.subTest(cell=index):
                source = "".join(cell["source"])
                ast.parse(source, feature_version=(3, 10))
                compile(source, str(NOTEBOOK), "exec")
        runner = load_campaign().CLIENT_RUNNER
        ast.parse(runner, feature_version=(3, 10))
        compile(runner, "client-runner.py", "exec")

    def test_setup_pins_source_and_cuda_wheel_index(self):
        source = "\n".join("".join(cell["source"]) for cell in code_cells())
        self.assertIn(SOURCE_COMMIT, source)
        self.assertIn("vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl", source)
        self.assertIn("sha256=9918be806fb2808c406547ff4f9f43870ac6ff28dc4b179291fcf532145bb50b", source)
        self.assertIn("https://download.pytorch.org/whl/cu129", source)
        for command in ("ngrok", "cloudflared", "sshd", "instance-operations/launch"):
            self.assertNotIn(command, source.lower())

    def test_setup_command_returns_completed_log_without_signalling_process(self):
        with tempfile.TemporaryDirectory() as temporary, patch("socket.socket") as socket:
            setup = load_setup_command(Path(temporary))
            process = Mock(pid=43100)
            process.wait.return_value = 0
            process.poll.return_value = 0

            def launch(argv, **kwargs):
                kwargs["stdout"].write("installation complete\n")
                return process

            setup.subprocess.Popen.side_effect = launch
            self.assertEqual(setup.setup_command(["python", "install.py"], "install.log"),
                             "installation complete\n")
            launch_call = setup.subprocess.Popen.call_args
            self.assertEqual(launch_call.args, (["python", "install.py"],))
            self.assertTrue(launch_call.kwargs["start_new_session"])
            setup.os.killpg.assert_not_called()
            process.wait.assert_called_once_with(timeout=15)
            socket.assert_not_called()

    def test_setup_timeout_kills_owned_group_and_preserves_diagnostic_log(self):
        with tempfile.TemporaryDirectory() as temporary, patch("socket.socket") as socket:
            setup = load_setup_command(Path(temporary))
            process = Mock(pid=43101)
            process.poll.return_value = None
            process.wait.side_effect = [subprocess.TimeoutExpired(["install"], 1), 0]
            setup.subprocess.Popen.return_value = process
            setup.time.monotonic.side_effect = [0, 0, 1.1, 1.1]
            with self.assertRaisesRegex(TimeoutError, "install.log exceeded 1 seconds"):
                setup.setup_command(["install"], "install.log", timeout=1)
            self.assertTrue(setup.subprocess.Popen.call_args.kwargs["start_new_session"])
            setup.os.killpg.assert_called_once_with(43101, signal.SIGKILL)
            self.assertEqual([call.kwargs["timeout"] for call in process.wait.call_args_list], [1, 15])
            self.assertTrue((Path(temporary) / "install.log").is_file())
            socket.assert_not_called()

    def test_setup_interrupt_kills_only_owned_group_and_propagates_interrupt(self):
        with tempfile.TemporaryDirectory() as temporary, patch("socket.socket") as socket:
            setup = load_setup_command(Path(temporary))
            process = Mock(pid=43102)
            process.poll.return_value = None
            process.wait.side_effect = [KeyboardInterrupt(), 0]
            setup.subprocess.Popen.return_value = process
            with self.assertRaises(KeyboardInterrupt):
                setup.setup_command(["install"], "install.log")
            self.assertTrue(setup.subprocess.Popen.call_args.kwargs["start_new_session"])
            setup.os.killpg.assert_called_once_with(43102, signal.SIGKILL)
            self.assertEqual(process.wait.call_count, 2)
            socket.assert_not_called()

    def test_server_commands_use_pinned_models_and_comparable_settings(self):
        campaign = load_campaign()
        for profile, model, revision, sequences, tokens in (
            ("baseline", "Qwen/Qwen2.5-1.5B-Instruct", FP16_REVISION, "1", "2048"),
            ("batched", "Qwen/Qwen2.5-1.5B-Instruct", FP16_REVISION, "32", "4096"),
            ("awq", "Qwen/Qwen2.5-1.5B-Instruct-AWQ", AWQ_REVISION, "32", "4096"),
        ):
            with self.subTest(profile=profile):
                command = campaign.server_command("/runtime/bin/python", profile)
                self.assertEqual(command[0], "/runtime/bin/python")
                values = dict(zip(command, command[1:]))
                for flag, expected in (("--model", model), ("--revision", revision),
                                       ("--tokenizer-revision", revision),
                                       ("--host", "127.0.0.1"), ("--served-model-name", "inference-model"),
                                       ("--dtype", "float16"), ("--max-model-len", "2048"),
                                       ("--max-num-seqs", sequences), ("--max-num-batched-tokens", tokens),
                                       ("--attention-backend", "TRITON_ATTN"),
                                       ("--seed", "42")):
                    self.assertEqual(values[flag], expected)
                self.assertIn("--enforce-eager", command)
                self.assertIn("--no-enable-prefix-caching", command)
                self.assertNotIn("--swap-space", command)
                self.assertEqual("--quantization" in command, profile == "awq")
                if profile == "awq":
                    self.assertEqual(values["--quantization"], "awq")

    def test_unknown_profile_fails_before_launch(self):
        campaign = load_campaign()
        with self.assertRaises((ValueError, KeyError)):
            campaign.server_command("/runtime/bin/python", "typo")

    def test_request_progress_retains_warmup_and_failed_partial_answers(self):
        campaign = load_campaign()
        result_type = dataclasses.make_dataclass("Result", ["request_id", "success", "ttft_s", "e2e_s",
                                                           "output_tokens", "text", "error"])
        results = [result_type(-1, True, 0.1, 0.2, 2, "warmup", None),
                   result_type(0, True, 0.2, 0.4, 3, "answer α", None),
                   result_type(1, False, None, 30, None, "partial answer", "timeout")]
        with tempfile.TemporaryDirectory() as temporary:
            progress = Path(temporary) / "progress.jsonl"
            hooks = load_client_hooks(campaign, progress)
            hooks.request_completion.side_effect = results

            def benchmark(config, environment):
                return [hooks.observed_request(request_id=index) for index in (-1, 0, 1)]

            hooks.run_benchmark.side_effect = benchmark
            config = {"label": "baseline-c1-r1", "num_requests": 2, "warmup_requests": 1}
            self.assertEqual(hooks.observed_benchmark(config, {}), results)
            rows = [json.loads(line) for line in (Path(temporary) / "partial-baseline-c1-r1.jsonl").read_text().splitlines()]
            self.assertEqual([row["phase"] for row in rows], ["warmup", "measured", "measured"])
            self.assertEqual([{key: value for key, value in row.items() if key != "phase"} for row in rows],
                             [dataclasses.asdict(result) for result in results])
            events = [json.loads(line) for line in progress.read_text().splitlines()]
            self.assertEqual(events[0]["event"], "case_start")
            self.assertEqual([event["completed"] for event in events[1:]], [1, 1, 2])
            self.assertEqual(events[-1]["failed"], 1)
            self.assertEqual(events[-1]["e2e_s"], 30)

    def test_case_saved_event_follows_index_write_and_is_emitted_once(self):
        campaign = load_campaign()
        with tempfile.TemporaryDirectory() as temporary:
            progress = Path(temporary) / "progress.jsonl"
            hooks = load_client_hooks(campaign, progress)
            index = Path(temporary) / "sweep.json"
            value = {"plan": [{"filename": "baseline-c1-r1.json", "status": "completed", "failed_requests": 1},
                              {"filename": "baseline-c4-r1.json", "status": "running"}]}

            def write(path, data, exclusive):
                path.write_text(json.dumps(data))

            hooks.write_json.side_effect = write
            def acknowledge(label):
                self.assertEqual(json.loads(index.read_text()), value)
                self.assertEqual(json.loads(progress.read_text())["event"], "case_complete")

            hooks.wait_checkpoint_ack = Mock(side_effect=acknowledge)
            hooks.observed_write(index, value)
            hooks.observed_write(index, value)
            events = [json.loads(line) for line in progress.read_text().splitlines()]
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["event"], "case_complete")
            self.assertEqual(events[0]["label"], "baseline-c1-r1")
            self.assertEqual(events[0]["failed"], 1)
            self.assertEqual(json.loads(index.read_text()), value)
            hooks.wait_checkpoint_ack.assert_called_once_with("baseline-c1-r1")

    def test_checkpoint_ack_requires_a_real_file_and_has_a_finite_timeout(self):
        campaign = load_campaign()
        with tempfile.TemporaryDirectory() as temporary:
            hooks = load_client_hooks(campaign, Path(temporary) / "progress.jsonl")
            hooks.time.monotonic = Mock(side_effect=[0, 120])
            with self.assertRaisesRegex(TimeoutError, "Checkpoint acknowledgement timed out"):
                hooks.wait_checkpoint_ack("baseline-c1-r1")
            hooks.time.sleep.assert_not_called()
            ack = Path(temporary) / "case-acks/baseline-c1-r1.ack"
            ack.parent.mkdir()
            ack.write_text("saved")
            hooks.time.monotonic = Mock(return_value=0)
            hooks.wait_checkpoint_ack("baseline-c1-r1")
            hooks.time.sleep.assert_not_called()
            ack.unlink()
            target = Path(temporary) / "other.txt"
            target.write_text("not an acknowledgement")
            ack.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                hooks.wait_checkpoint_ack("baseline-c1-r1")

    def test_checkpoints_preserve_raw_state_and_earlier_snapshot_bytes(self):
        campaign = load_campaign()
        with tempfile.TemporaryDirectory() as temporary:
            session = Path(temporary) / "session"
            session.mkdir()
            status = session / "session.json"
            status.write_text('{"status":"running","profiles":[{"status":"running"}]}\n')
            raw = session / "partial-baseline-c1-r1.jsonl"
            raw.write_bytes(b'{"request_id":0,"text":"first"}\n')
            original_status = status.read_bytes()
            first = campaign.export_checkpoint(session, "case-001")
            original_archive = first.read_bytes()
            raw.write_bytes(raw.read_bytes() + b'{"request_id":1,"text":"second"}\n')
            second = campaign.export_checkpoint(session, "baseline")
            self.assertEqual(status.read_bytes(), original_status)
            self.assertEqual(first.read_bytes(), original_archive)
            for archive, count in ((first, 1), (second, 2)):
                with zipfile.ZipFile(archive) as output:
                    metadata = json.loads(output.read("checkpoint.json"))
                    self.assertEqual(metadata["kind"], "partial_checkpoint")
                    self.assertFalse(metadata["final_campaign"])
                    self.assertEqual(output.read("session/session.json"), original_status)
                    payload = output.read("session/" + raw.name)
                    self.assertEqual(len(payload.splitlines()), count)
                    hashes = json.loads(output.read("session/sha256.json"))
                    self.assertEqual(hashes[raw.name], hashlib.sha256(payload).hexdigest())
            self.assertFalse((session / "sha256.json").exists())

    def test_cleanup_signals_only_the_owned_process_group(self):
        campaign = load_campaign()
        process = SimpleNamespace(pid=43210, wait=lambda timeout: 0)
        with patch.object(campaign.subprocess, "Popen", return_value=process) as launch, \
                patch.object(campaign.os, "killpg") as kill:
            owned = campaign.start_owned(["python", "worker.py"], cwd="/work")
            launch.assert_called_once_with(["python", "worker.py"], start_new_session=True, cwd="/work")
            campaign.stop_owned(owned)
            self.assertEqual(kill.call_args_list[0].args, (43210, signal.SIGTERM))
            self.assertEqual(kill.call_args_list[-1].args, (43210, signal.SIGKILL))
            kill.reset_mock()
            with self.assertRaises(ValueError):
                campaign.stop_owned(SimpleNamespace(pid=43210))
            kill.assert_not_called()
            self.assertEqual(campaign._OWNED_PROCESSES, {})

    def test_cleanup_escalates_when_owned_process_does_not_exit(self):
        campaign = load_campaign()
        waits = iter([subprocess.TimeoutExpired(["worker"], 15), 0])

        def wait(timeout):
            result = next(waits)
            if isinstance(result, Exception):
                raise result
            return result

        process = SimpleNamespace(pid=43211, wait=wait)
        with patch.object(campaign.subprocess, "Popen", return_value=process), \
                patch.object(campaign.os, "killpg") as kill:
            campaign.stop_owned(campaign.start_owned(["worker"]))
        self.assertEqual([call.args for call in kill.call_args_list],
                         [(43211, signal.SIGTERM), (43211, signal.SIGKILL)])
        self.assertEqual(campaign._OWNED_PROCESSES, {})

    def test_existing_evidence_is_rejected_before_any_process_or_socket(self):
        campaign = load_campaign()
        with tempfile.TemporaryDirectory() as temporary:
            session = Path(temporary) / "session"
            session.mkdir()
            marker = session / "keep.txt"
            marker.write_text("original")
            with patch.object(campaign.subprocess, "Popen") as launch, patch("socket.socket") as socket:
                with self.assertRaises(FileExistsError):
                    campaign.run_campaign(ROOT, "/runtime/python", session, {}, {})
                launch.assert_not_called()
                socket.assert_not_called()
            self.assertEqual(marker.read_text(), "original")
            self.assertEqual(sorted(path.name for path in session.iterdir()), ["keep.txt"])
            archive = Path(temporary) / "other.zip"
            archive.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                campaign.run_campaign(ROOT, "/runtime/python", archive.with_suffix(""), {}, {})
            self.assertEqual(archive.read_bytes(), b"existing")

    def simulate_campaign(self, temporary, failed_module=None, measured_failure=False, interrupted=False,
                          mode="PILOT", checkpoint_download=None):
        campaign = load_campaign()
        session = Path(temporary) / "new session"
        gpu = {"name": "NVIDIA T4", "uuid": "GPU-fixture", "driver_version": "575.57.08"}
        calls, stopped, processes = [], [], []

        def start(command, **kwargs):
            process = SimpleNamespace(pid=44000 + len(processes))
            processes.append(process)
            return process

        def logged(command, log, cwd, env, allowed=(0,), timeout=3600, **options):
            module = ("inference_lab.sweep" if log.name == "sweep.log" else
                      command[command.index("-m") + 1] if "-m" in command else "tokenizer")
            calls.append((module, command, allowed))
            log.write_text("fixture log\n")
            if module == "inference_lab.sweep":
                output = Path(command[command.index("--output-dir") + 1])
                output.mkdir()
                profile = command[command.index("--profile") + 1]
                (output / (profile + "-c1-r1.json")).write_text('{"raw": "preserved"}\n')
            if failed_module == module:
                if interrupted:
                    raise KeyboardInterrupt()
                raise RuntimeError("fixture failure")
            if module == "inference_lab.sweep" and options.get("on_case") is not None:
                options["on_case"]({"event": "case_complete", "label": profile + "-c1-r1", "failed": 0})
            return 1 if module == measured_failure else 0

        with patch.object(campaign, "start_owned", side_effect=start), \
                patch.object(campaign, "stop_owned", side_effect=lambda process: stopped.append(process)), \
                patch.object(campaign, "wait_ready", side_effect=(RuntimeError("fixture failure")
                             if failed_module == "readiness" else None)), \
                patch.object(campaign, "observe_gpu"), \
                patch.object(campaign, "capture_metrics"), \
                patch.object(campaign, "run_logged", side_effect=logged), \
                patch("socket.socket"), patch("sys.stdout", new_callable=io.StringIO):
            archive = campaign.run_campaign(ROOT, "/runtime/python", session, gpu, {"vllm": "0.32.0"},
                                            mode=mode, checkpoint_download=checkpoint_download)
        return session, archive, calls, processes, [process for process in stopped if process is not None]

    def test_pilot_is_explicit_and_full_preserves_the_original_workload(self):
        originals = {name: (ROOT / "configs" / name).read_bytes()
                     for name in ("gpu-experiment.json", "quality.json")}
        for mode, expected, group in (("PILOT", (12, 64, 2, 30.0), "qwen2.5-1.5b-colab-pilot"),
                                      ("FULL", (120, 192, 8, 120.0), "qwen2.5-1.5b")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                session, archive, calls, processes, stopped = self.simulate_campaign(temporary, mode=mode)
                config = json.loads((session / ("benchmark-" + mode.lower() + "-config.json")).read_text())
                self.assertEqual(tuple(config[key] for key in ("num_requests", "max_tokens", "warmup_requests", "timeout_s")), expected)
                self.assertEqual(config["comparison_group"], group)
                self.assertEqual(config["seed"], 42)
                self.assertFalse(config["ignore_eos"])
                state = json.loads((session / "session.json").read_text())
                self.assertEqual(state["mode"], mode)
                self.assertEqual(state["experiment_kind"], "pilot_gpu_check" if mode == "PILOT" else "full_gpu_experiment")
                self.assertEqual(state["budgets"]["case_s"], 180 if mode == "PILOT" else 3600)
                self.assertEqual(state["budgets"]["overall_s"], 1800 if mode == "PILOT" else 10800)
                for profile in ("baseline", "batched", "awq"):
                    environment = json.loads((session / profile / "environment.json").read_text())
                    self.assertEqual(environment["mode"], mode)
                    self.assertIn("included in client elapsed time", environment["client_observer"])
                    self.assertFalse(environment["kubernetes_validated"])
        self.assertEqual({name: (ROOT / "configs" / name).read_bytes() for name in originals}, originals)

    def test_checkpoint_download_failure_keeps_collecting_and_records_unconfirmed_delivery(self):
        with tempfile.TemporaryDirectory() as temporary:
            download = Mock(side_effect=RuntimeError("browser blocked download"))
            session, archive, calls, processes, stopped = self.simulate_campaign(
                temporary, checkpoint_download=download)
            state = json.loads((session / "session.json").read_text())
            self.assertEqual(state["status"], "completed")
            self.assertEqual(state["completed_cases"], 3)
            self.assertEqual(download.call_count, 4)
            self.assertEqual(len(state["checkpoint_download_attempts"]), 4)
            for profile in ("baseline", "batched", "awq"):
                self.assertTrue((session / profile / "case-acks" / (profile + "-c1-r1.ack")).is_file())
            for attempt in state["checkpoint_download_attempts"]:
                self.assertEqual(attempt["error"], "browser blocked download")
                self.assertFalse(attempt["browser_receipt_confirmed"])
                self.assertTrue((session.parent / attempt["archive"]).is_file())
            self.assertTrue(archive.is_file())
            self.assertEqual(stopped, processes)

    def test_client_case_sweep_and_campaign_timeouts_stop_only_owned_processes(self):
        for budget in ("case", "sweep", "campaign"):
            with self.subTest(budget=budget), tempfile.TemporaryDirectory() as temporary:
                campaign = load_campaign()
                process = Mock(pid=43212)
                process.wait.side_effect = [subprocess.TimeoutExpired(["client"], 1), 0, 0]
                progress = Path(temporary) / "progress.jsonl"
                progress.write_text(json.dumps({"event": "case_start", "label": "baseline-c1-r1",
                                                "total": 12, "monotonic": 0}) + "\n")
                options = ({"progress_path": progress, "case_timeout": 180} if budget == "case" else
                           {"timeout": 1} if budget == "sweep" else {"deadline": 1})
                clocks = [0, 181] if budget == "case" else [0, 2] if budget == "sweep" else [0, 0, 2]
                with patch.object(campaign.subprocess, "Popen", return_value=process) as launch, \
                        patch.object(campaign.os, "killpg") as kill, \
                        patch.object(campaign.time, "monotonic", side_effect=clocks), \
                        patch("socket.socket") as socket, patch("sys.stdout", new_callable=io.StringIO):
                    with self.assertRaises(TimeoutError):
                        campaign.run_logged(["client"], Path(temporary) / "sweep.log", ROOT, {}, **options)
                    self.assertTrue(launch.call_args.kwargs["start_new_session"])
                    self.assertEqual([call.args for call in kill.call_args_list],
                                     [(43212, signal.SIGTERM), (43212, signal.SIGKILL)])
                    self.assertEqual(campaign._OWNED_PROCESSES, {})
                    socket.assert_not_called()

    def test_progress_waits_for_complete_json_lines_before_emitting_case_checkpoint(self):
        campaign = load_campaign()
        with tempfile.TemporaryDirectory() as temporary:
            progress = Path(temporary) / "progress.jsonl"
            event = json.dumps({"event": "case_complete", "label": "baseline-c1-r1", "failed": 0})
            progress.write_text(event)
            process = Mock(pid=43213)
            waits = 0

            def wait(timeout):
                nonlocal waits
                waits += 1
                if waits == 1:
                    raise subprocess.TimeoutExpired(["client"], timeout)
                with progress.open("a") as output:
                    output.write("\n")
                return 0

            process.wait.side_effect = wait
            saved = Mock()
            with patch.object(campaign, "start_owned", return_value=process), \
                    patch.object(campaign, "stop_owned") as stop, \
                    patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(campaign.run_logged(["client"], Path(temporary) / "sweep.log", ROOT, {},
                                                     progress_path=progress, on_case=saved), 0)
            saved.assert_called_once_with(json.loads(event))
            stop.assert_called_once_with(process)

    def test_campaign_runs_all_profiles_and_exports_raw_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            session, archive, calls, processes, stopped = self.simulate_campaign(temporary)
            state = json.loads((session / "session.json").read_text())
            self.assertEqual(state["status"], "completed")
            self.assertFalse(state["kubernetes_validated"])
            self.assertEqual([row["profile"] for row in state["profiles"]], ["baseline", "batched", "awq"])
            self.assertEqual(stopped, processes)
            sweeps = [command for module, command, _ in calls if module == "inference_lab.sweep"]
            self.assertEqual(len(sweeps), 3)
            for command in sweeps:
                offset = command.index("--concurrency")
                self.assertEqual(command[offset + 1:offset + 4], ["1", "4", "8"])
                self.assertEqual(command[command.index("--repetitions") + 1], "3")
            with zipfile.ZipFile(archive) as output:
                hashes = json.loads(output.read(session.name + "/sha256.json"))
                for relative, digest in hashes.items():
                    self.assertEqual(hashlib.sha256(output.read(session.name + "/" + relative)).hexdigest(), digest)
                self.assertIn("baseline/sweep/baseline-c1-r1.json", hashes)
            first_case = session.parent / (session.name + "-checkpoint-case-01.zip")
            first_profile = session.parent / (session.name + "-checkpoint-profile-baseline.zip")
            with zipfile.ZipFile(first_case) as output:
                snapshot = json.loads(output.read(session.name + "/session.json"))
                self.assertEqual(snapshot["status"], "running")
                self.assertEqual(snapshot["profiles"][0]["status"], "running")
                self.assertNotIn(session.name + "/baseline/case-acks/baseline-c1-r1.ack", output.namelist())
                self.assertFalse(json.loads(output.read("checkpoint.json"))["final_campaign"])
            with zipfile.ZipFile(first_profile) as output:
                snapshot = json.loads(output.read(session.name + "/session.json"))
                self.assertEqual(snapshot["status"], "running")
                self.assertEqual(snapshot["profiles"][0]["status"], "completed")
                self.assertIn(session.name + "/baseline/case-acks/baseline-c1-r1.ack", output.namelist())

    def test_failed_requests_or_answer_checks_remain_visible_without_dropping_profiles(self):
        for module in ("sweep", "quality"):
            with self.subTest(module=module), tempfile.TemporaryDirectory() as temporary:
                session, archive, calls, processes, stopped = self.simulate_campaign(
                    temporary, measured_failure="inference_lab." + module)
                state = json.loads((session / "session.json").read_text())
                self.assertEqual(state["status"], "completed_with_failed_checks")
                self.assertTrue(state["checks_failed"])
                self.assertEqual([row[module + "_exit_code"] for row in state["profiles"]], [1, 1, 1])
                self.assertTrue(archive.exists())
                self.assertEqual(stopped, processes)

    def test_campaign_failure_cleans_up_and_exports_partial_evidence(self):
        for failure in ("tokenizer", "readiness", "inference_lab.sweep", "inference_lab.report"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                session, archive, calls, processes, stopped = self.simulate_campaign(temporary, failed_module=failure)
                state = json.loads((session / "session.json").read_text())
                self.assertEqual(state["status"], "aborted")
                self.assertIn("fixture failure", state["error"])
                self.assertEqual(stopped, processes)
                self.assertTrue((session / "error.txt").exists())
                with zipfile.ZipFile(archive) as output:
                    self.assertIn(session.name + "/error.txt", output.namelist())

    def test_interrupt_keeps_partial_results_and_stops_server(self):
        with tempfile.TemporaryDirectory() as temporary:
            session, archive, calls, processes, stopped = self.simulate_campaign(
                temporary, failed_module="inference_lab.sweep", interrupted=True)
            state = json.loads((session / "session.json").read_text())
            self.assertEqual(state["status"], "interrupted")
            self.assertEqual(state["profiles"][0]["status"], "interrupted")
            self.assertEqual(stopped, processes)
            with zipfile.ZipFile(archive) as output:
                self.assertIn(session.name + "/baseline/sweep/baseline-c1-r1.json", output.namelist())

    def test_export_refuses_symlinks_and_existing_archive(self):
        campaign = load_campaign()
        with tempfile.TemporaryDirectory() as temporary:
            session = Path(temporary) / "session"
            session.mkdir()
            secret = Path(temporary) / "private.txt"
            secret.write_text("not evidence")
            (session / "linked.txt").symlink_to(secret)
            with self.assertRaises(ValueError):
                campaign.export_session(session)
            self.assertFalse(session.with_suffix(".zip").exists())
            (session / "linked.txt").unlink()
            archive = session.with_suffix(".zip")
            archive.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                campaign.export_session(session)
            self.assertEqual(archive.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
