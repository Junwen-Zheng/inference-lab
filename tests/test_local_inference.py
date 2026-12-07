import copy
import importlib.util
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

from inference_lab.metrics import RequestResult


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("local_inference", ROOT / "scripts/local-inference.py")
LOCAL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LOCAL)
LOCK = json.loads((ROOT / "configs/local-runtime-lock.json").read_text())


class LocalInferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.log = ("llama_prepare_model_devices: using device Metal (Apple M4) (test) - 12000 MiB free\n"
                    "load_tensors: offloaded 29/29 layers to GPU\n"
                    "load_tensors: Metal model buffer size = 3400.00 MiB\n")

    def observation(self, slots=4):
        return ({"total_slots": slots, "default_generation_settings": {"n_ctx": 2048}},
                [{"id": index, "n_ctx": 2048} for index in range(slots)],
                {"data": [{"id": "inference-model"}]})

    def test_qwen_formatter_keeps_request_tags_before_assistant_prefix(self):
        for tag in ("Warmup tag: 0", "Request tag: 0123456789abcdef"):
            with self.subTest(tag=tag):
                message = "Reply with one sentence about the Moon.\n" + tag
                prompt = LOCAL.format_prompt(message)
                self.assertIn("<|im_start|>user\n" + message + "<|im_end|>\n", prompt)
                self.assertEqual(prompt.count("<|im_start|>user\n"), 1)
                self.assertEqual(prompt.count("<|im_start|>assistant\n"), 1)
                self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))
                self.assertNotIn(tag, prompt.rsplit("<|im_start|>assistant\n", 1)[1])

    def test_profile_commands_preserve_context_and_fixed_policy(self):
        commands = [LOCAL.server_command("server", "same.gguf", count, 12345) for count in (1, 4)]
        for count, command in zip((1, 4), commands):
            option = lambda name: command[command.index(name) + 1]
            self.assertEqual(int(option("--ctx-size")) // count, 2048)
            self.assertEqual(option("--kv-unified-per-slot"), "2048")
            self.assertEqual(option("--parallel"), str(count))
            self.assertEqual(option("--host"), "127.0.0.1")
            self.assertEqual(option("--gpu-layers"), "all")
            self.assertEqual(option("--fit"), "off")
            self.assertEqual(option("--cache-ram"), "0")
            self.assertEqual(int(option("--threads")), LOCK["serving"]["threads"])
            self.assertEqual(int(option("--batch-size")), LOCK["serving"]["batch_size"])
            self.assertEqual(int(option("--ubatch-size")), LOCK["serving"]["ubatch_size"])
        self.assertIn("--no-cont-batching", commands[0])
        self.assertIn("--cont-batching", commands[1])

    def test_all_profile_commands_capture_metal_startup_evidence(self):
        for profile in LOCK["profiles"]:
            with self.subTest(profile=profile["name"]):
                command = LOCAL.server_command("server", "model.gguf", profile["slots"], 12345)
                self.assertIn("--log-verbosity", command)
                verbosity = int(command[command.index("--log-verbosity") + 1])
                # The pinned runtime routes backend INFO messages through trace level 4.
                self.assertGreaterEqual(verbosity, 4)

    def test_lock_policy_drift_is_rejected_instead_of_ignored(self):
        LOCAL.validate_lock(copy.deepcopy(LOCK))
        for target in ("context_per_slot", "threads", "profile_slots", "profile_order"):
            with self.subTest(target=target):
                lock = copy.deepcopy(LOCK)
                if target == "profile_slots":
                    lock["profiles"][1]["slots"] = 2
                elif target == "profile_order":
                    lock["profiles"].reverse()
                else:
                    lock["serving"][target] += 1
                with self.assertRaises(ValueError):
                    LOCAL.validate_lock(lock)

    def test_metal_observation_requires_positive_layer_offload(self):
        for count in (1, 4):
            self.assertEqual(LOCAL.validate_server_observation(*self.observation(count), self.log, count)
                             ["accelerator"], "Apple Metal")
        for log in ("Metal supported\nload_tensors: offloaded 0/29 layers to GPU\n",
                    "load_tensors: offloaded 29/29 layers to GPU\nCPU model buffer size = 3400 MiB\n",
                    "Metal available\nload_tensors: offloaded 29/29 layers to GPU\n",
                    self.log.replace("29/29", "30/29")):
            with self.subTest(log=log), self.assertRaises(ValueError):
                LOCAL.validate_server_observation(*self.observation(), log, 4)

    def test_actual_mtl_mapped_startup_with_observed_api_responses(self):
        log = ("0.00.116.634 I cmn  common_param: common_params_print_info: build 1 (1579b02) with AppleClang for Darwin arm64\n"
               "0.00.116.636 I cmn  common_param: common_params_print_info: verbosity = 4 (adjust with the `-lv N` CLI arg)\n"
               "0.00.116.639 I cmn  common_param:   - MTL0    : Apple M4 (12124 MiB, 12123 MiB free)\n"
               "0.00.156.484 I llama_prepare_model_devices: using device MTL0 (Apple M4) (unknown id) - 12123 MiB free\n"
               "0.02.650.387 I load_tensors: offloaded 29/29 layers to GPU\n"
               "0.02.650.395 I load_tensors:   CPU_Mapped model buffer size =   445.12 MiB\n"
               "0.02.650.396 I load_tensors:  MTL0_Mapped model buffer size =   445.12 MiB\n"
               "0.02.650.397 I load_tensors:  MTL0_Mapped model buffer size =  2499.55 MiB\n"
               "0.02.653.605 I ggml_metal_init: found device: Apple M4\n"
               "0.02.653.609 I ggml_metal_init: picking default device: Apple M4\n"
               "0.02.657.341 I llama_kv_cache:       MTL0 KV buffer size =    56.00 MiB\n"
               "0.02.664.271 I sched_reserve:       MTL0 compute buffer size =    16.63 MiB\n"
               "0.02.761.644 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 2048, kv_unified = 'false'\n")
        props = {"default_generation_settings": {"n_ctx": 2048}, "total_slots": 1}
        slots = [{"id": 0, "n_ctx": 2048, "speculative": False, "is_processing": False}]
        models = {"object": "list", "data": [{"id": "inference-model", "aliases": ["inference-model"]}]}
        observed = LOCAL.validate_server_observation(props, slots, models, log, 1)
        self.assertEqual(observed["offloaded_layers"], 29)
        self.assertEqual(observed["model_layers"], 29)
        self.assertEqual(observed["accelerator"], "Apple Metal")

    def test_metal_buffer_variants_include_positive_fractional_sizes(self):
        for device in ("MTL0", "MTL1", "Metal"):
            for suffix in ("", "_Mapped", "_Private"):
                for size in ("0.25", "445.12"):
                    log = (f"llama_prepare_model_devices: using device {device} (Apple M4)\n"
                           "load_tensors: offloaded 29/29 layers to GPU\n"
                           f"load_tensors: {device}{suffix} model buffer size = {size} MiB\n")
                    with self.subTest(device=device, suffix=suffix, size=size):
                        self.assertEqual(LOCAL.validate_server_observation(*self.observation(), log, 4)
                                         ["accelerator"], "Apple Metal")

    def test_discovery_or_kv_allocation_does_not_prove_metal_model_offload(self):
        prefix = ("llama_prepare_model_devices: using device MTL0 (Apple M4)\n"
                  "load_tensors: offloaded 29/29 layers to GPU\n")
        logs = [
            "device_info: - MTL0 : Apple M4\nload_tensors: offloaded 29/29 layers to GPU\n",
            prefix + "llama_kv_cache: MTL0 KV buffer size = 56.00 MiB\n",
            prefix + "sched_reserve: MTL0 compute buffer size = 16.63 MiB\n",
            prefix + "load_tensors: MTL0_Mapped model buffer size = 0.00 MiB\n"
                     "load_tensors: MTL0_Private model buffer size = 0 MiB\n",
            "device_info: - MTL0 : Apple M4\n"
            "ggml_metal_init: found device: Apple M4\n"
            "llama_prepare_model_devices: using device CUDA0 (NVIDIA GPU)\n"
            "load_tensors: offloaded 29/29 layers to GPU\n"
            "load_tensors: CUDA0 model buffer size = 3400 MiB\n",
            prefix + "load_tensors: CPU model buffer size = 3400 MiB\n",
            prefix + "load_tensors: MTL1 model buffer size = 3400 MiB\n",
        ]
        for log in logs:
            with self.subTest(log=log), self.assertRaises(ValueError):
                LOCAL.validate_server_observation(*self.observation(), log, 4)

    def test_buffer_names_require_exact_metal_device_boundaries(self):
        for buffer in ("CPU_Metal", "NotMetal", "MTL0x", "MTL01", "MTL0_CPU", "MetalXYZ"):
            log = ("llama_prepare_model_devices: using device MTL0 (Apple M4)\n"
                   "load_tensors: offloaded 29/29 layers to GPU\n"
                   f"load_tensors: {buffer} model buffer size = 3400 MiB\n")
            with self.subTest(buffer=buffer), self.assertRaises(ValueError):
                LOCAL.validate_server_observation(*self.observation(), log, 4)

    def test_all_requested_gpu_layers_must_actually_be_offloaded(self):
        for layers in ("0/29", "28/29", "30/29", "0/0", "29/0", "-1/29"):
            log = self.log.replace("29/29", layers)
            with self.subTest(layers=layers), self.assertRaises(ValueError):
                LOCAL.validate_server_observation(*self.observation(), log, 4)

    def test_context_slot_count_and_alias_drift_fail(self):
        for target in ("props_context", "props_slots", "slot_context", "slot_count", "alias"):
            with self.subTest(target=target):
                props, slots, models = self.observation()
                if target == "props_context":
                    props["default_generation_settings"]["n_ctx"] = 512
                elif target == "props_slots":
                    props["total_slots"] = 1
                elif target == "slot_context":
                    slots[-1]["n_ctx"] = 512
                elif target == "slot_count":
                    slots.pop()
                else:
                    models["data"][0]["id"] = "wrong-model"
                with self.assertRaises(ValueError):
                    LOCAL.validate_server_observation(props, slots, models, self.log, 4)

    def test_ready_server_without_offload_logs_is_not_metal_evidence(self):
        log = ("0.00.122.269 I cmn common_param: common_params_print_info: verbosity = 3\n"
               "0.02.870.272 I srv load_model: initializing, n_slots = 1, n_ctx_slot = 2048\n"
               "0.02.875.465 I srv server_run_i: model loaded\n"
               "0.02.875.646 I srv server_on_li: listening on http://127.0.0.1:12345\n")
        with self.assertRaisesRegex(ValueError, "does not prove real Metal layer offload"):
            LOCAL.validate_server_observation(*self.observation(1), log, 1)

    def test_cached_download_is_hashed_without_network(self):
        model = self.directory / "model.gguf"
        model.write_bytes(b"GGUF model bytes")
        with patch.object(LOCAL, "run_bounded") as run:
            LOCAL.download("https://example.test/model", model, LOCAL.sha256(model))
        run.assert_not_called()

    def test_complete_partial_promotes_atomically_without_network(self):
        model = self.directory / "model.gguf"
        partial = self.directory / "model.gguf.part"
        partial.write_bytes(b"GGUF complete partial")
        digest = LOCAL.sha256(partial)
        with patch.object(LOCAL, "run_bounded") as run:
            LOCAL.download("https://example.test/model", model, digest)
        run.assert_not_called()
        self.assertEqual(LOCAL.sha256(model), digest)
        self.assertFalse(partial.exists())

    def test_wrong_cached_model_is_not_overwritten(self):
        model = self.directory / "model.gguf"
        model.write_bytes(b"do not overwrite")
        with patch.object(LOCAL, "run_bounded") as run, self.assertRaises(ValueError):
            LOCAL.download("https://example.test/model", model, "0" * 64)
        run.assert_not_called()
        self.assertEqual(model.read_bytes(), b"do not overwrite")

    def test_wrong_download_never_becomes_a_model(self):
        model = self.directory / "model.gguf"
        partial = self.directory / "model.gguf.part"
        def corrupt_download(*args):
            partial.write_bytes(b"bad download")
        with patch.object(LOCAL, "run_bounded", side_effect=corrupt_download), self.assertRaises(ValueError):
            LOCAL.download("https://example.test/model", model, "0" * 64)
        self.assertFalse(model.exists())
        self.assertFalse(partial.exists())

    def test_interrupted_download_retains_partial_for_resume(self):
        model = self.directory / "model.gguf"
        partial = self.directory / "model.gguf.part"
        def interrupted(*args):
            partial.write_bytes(b"partial")
            raise TimeoutError("download budget")
        with patch.object(LOCAL, "run_bounded", side_effect=interrupted), self.assertRaises(TimeoutError):
            LOCAL.download("https://example.test/model", model, "0" * 64)
        self.assertFalse(model.exists())
        self.assertEqual(partial.read_bytes(), b"partial")

    def test_command_failure_and_timeout_are_bounded_and_recorded(self):
        with self.assertRaisesRegex(RuntimeError, "exited 7"):
            LOCAL.run_bounded([sys.executable, "-c", "raise SystemExit(7)"], self.directory / "exit.log", 5)
        with self.assertRaises(TimeoutError):
            LOCAL.run_bounded([sys.executable, "-c", "import time; time.sleep(20)"],
                              self.directory / "timeout.log", 0.05)
        command = json.loads((self.directory / "timeout.command.json").read_text())
        self.assertEqual(command["budget_s"], 0.05)

    def test_cleanup_does_not_signal_finished_process(self):
        process = Mock()
        process.poll.return_value = 0
        with patch.object(LOCAL.os, "killpg") as kill:
            LOCAL.stop_owned(process)
        kill.assert_not_called()

    def test_cleanup_escalates_only_the_owned_process_group(self):
        process = Mock(pid=123456)
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("server", 5), None]
        with patch.object(LOCAL.os, "killpg") as kill:
            LOCAL.stop_owned(process)
        self.assertEqual([call.args for call in kill.call_args_list],
                         [(123456, signal.SIGTERM), (123456, signal.SIGKILL)])

    def test_environment_cannot_override_serving_policy_or_leak_auth(self):
        with patch.dict(LOCAL.os.environ, {"LLAMA_ARG_CTX_SIZE": "16", "GGML_METAL_PATH_RESOURCES": "/bad",
                                         "INFERENCE_API_KEY": "secret", "PATH": "/tools"}, clear=True):
            self.assertEqual(LOCAL.clean_environment(), {"PATH": "/tools"})

    def prepared(self):
        root = self.directory / "repo"
        cache = root / ".cache"
        results = root / "results"
        (root / "configs").mkdir(parents=True)
        (cache / "build/bin").mkdir(parents=True)
        (cache / "models").mkdir()
        results.mkdir()
        lockpath = root / "configs/local-runtime-lock.json"
        lockpath.write_text(json.dumps(LOCK))
        binary = cache / "build/bin/llama-server"
        f16 = cache / "models" / LOCK["model"]["filename"]
        q4 = cache / "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
        for path in (binary, f16, q4):
            path.write_bytes(path.name.encode())
        metadata = {"lock_sha256": LOCAL.sha256(lockpath), "server_sha256": LOCAL.sha256(binary),
                    "f16_sha256": LOCAL.sha256(f16), "q4_sha256": LOCAL.sha256(q4),
                    "runtime_commit": LOCK["runtime"]["commit"]}
        (cache / "prepared.json").write_text(json.dumps(metadata))
        return root, cache, results, binary, f16, q4

    def test_modified_prepared_model_fails_before_server_launch(self):
        root, cache, results, binary, f16, q4 = self.prepared()
        f16.write_bytes(b"changed")
        with patch.object(LOCAL.subprocess, "Popen") as start, self.assertRaisesRegex(ValueError, "integrity"):
            LOCAL.verify(root, cache, results, copy.deepcopy(LOCK))
        start.assert_not_called()

    def test_failed_request_preserves_journal_and_cleans_server(self):
        root, cache, results, binary, f16, q4 = self.prepared()
        props, slots, models = self.observation(1)
        def get_json(port, path):
            return {"/health": {"status": "ok"}, "/props": props, "/slots": slots,
                    "/v1/models": models}[path]
        def failed_request(config, environment=None, on_result=None, prompt_formatter=None):
            on_result(RequestResult(request_id=0, error="TimeoutError: total time budget", e2e_s=30))
            return {"summary": {"failed": 1}}
        process = Mock(pid=123456)
        process.poll.return_value = None
        with patch.object(LOCAL.socket, "socket") as socket, \
                patch.object(LOCAL.subprocess, "Popen", return_value=process), \
                patch.object(LOCAL, "get_json", side_effect=get_json), \
                patch.object(LOCAL, "validate_server_observation", return_value={"accelerator": "Apple Metal"}), \
                patch.object(LOCAL, "stop_owned") as stop, \
                patch("inference_lab.benchmark.run_benchmark", side_effect=failed_request), \
                self.assertRaisesRegex(RuntimeError, "request failure"):
            socket.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 12345)
            LOCAL.verify(root, cache, results, copy.deepcopy(LOCK))
        stop.assert_called_once_with(process)
        journal = json.loads((results / "f16-serial/requests.jsonl").read_text())
        self.assertFalse(journal["success"])
        self.assertIn("time budget", journal["error"])
        self.assertFalse((results / "progress.json").exists())

    def test_all_profiles_require_real_request_results_before_returning_success(self):
        root, cache, results, binary, f16, q4 = self.prepared()
        started = []
        configs = []
        def start(argv, **kwargs):
            started.append(argv)
            kwargs["stdout"].write(self.log.encode())
            kwargs["stdout"].flush()
            process = Mock(pid=100000 + len(started))
            process.poll.return_value = None
            return process
        def get_json(port, path):
            slots_count = int(started[-1][started[-1].index("--parallel") + 1])
            props, slots, models = self.observation(slots_count)
            return {"/health": {"status": "ok"}, "/props": props, "/slots": slots,
                    "/v1/models": models}[path]
        def completions(config, environment=None, on_result=None, prompt_formatter=None):
            configs.append((config, environment))
            self.assertIs(prompt_formatter, LOCAL.format_prompt)
            rows = [json.loads(line) for line in Path(config["workload"]).read_text().splitlines()]
            self.assertEqual(rows, [{"prompt": "Reply with one sentence about the Moon."}])
            for index in range(-1, 4):
                on_result(RequestResult(request_id=index, success=True, prompt_tokens=20,
                                        output_tokens=3, text="The Moon orbits Earth.",
                                        ttft_s=0.02, e2e_s=0.05, status_code=200))
            return {"summary": {"failed": 0}}
        with patch.object(LOCAL.socket, "socket") as socket, \
                patch.object(LOCAL.subprocess, "Popen", side_effect=start), \
                patch.object(LOCAL, "get_json", side_effect=get_json), \
                patch.object(LOCAL, "stop_owned") as stop, \
                patch("inference_lab.benchmark.run_benchmark", side_effect=completions):
            socket.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 12345)
            evidence = LOCAL.verify(root, cache, results, copy.deepcopy(LOCK))
        self.assertEqual(evidence["completed_profiles"], ["f16-serial", "f16-batched", "q4-batched"])
        self.assertEqual(evidence["request_count"], 12)
        self.assertEqual(stop.call_count, 3)
        self.assertEqual([environment["slots"] for config, environment in configs], [1, 4, 4])
        for config, environment in configs:
            self.assertEqual(config["backend"], "llama_cpp")
            self.assertFalse(environment["cache_prompt"])
            self.assertEqual(environment["prompt_template"], "qwen2.5-chatml")
            self.assertEqual(config["num_requests"], 4)
            self.assertEqual(config["max_tokens"], 16)
            self.assertFalse(config["ignore_eos"])
        for profile in evidence["completed_profiles"]:
            journal = (results / profile / "requests.jsonl").read_text().splitlines()
            self.assertEqual(len(journal), 5)
            self.assertTrue(all(json.loads(line)["success"] for line in journal))

    def test_server_exit_fails_without_running_requests_and_always_cleans_up(self):
        root, cache, results, binary, f16, q4 = self.prepared()
        process = Mock(pid=123456)
        process.poll.return_value = 2
        with patch.object(LOCAL.socket, "socket") as socket, \
                patch.object(LOCAL.subprocess, "Popen", return_value=process), \
                patch.object(LOCAL, "stop_owned") as stop, \
                patch("inference_lab.benchmark.run_benchmark") as benchmark, \
                self.assertRaisesRegex(RuntimeError, "server exited"):
            socket.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 12345)
            LOCAL.verify(root, cache, results, copy.deepcopy(LOCK))
        benchmark.assert_not_called()
        stop.assert_called_once_with(process)
        self.assertFalse((results / "progress.json").exists())

    def test_changed_lock_fails_before_server_launch(self):
        root, cache, results, binary, f16, q4 = self.prepared()
        (root / "configs/local-runtime-lock.json").write_text("{}")
        with patch.object(LOCAL.subprocess, "Popen") as start, self.assertRaisesRegex(ValueError, "lock changed"):
            LOCAL.verify(root, cache, results, copy.deepcopy(LOCK))
        start.assert_not_called()

    def test_cli_failure_exports_diagnostics_with_nonzero_status(self):
        root = self.directory / "repo"
        (root / "configs").mkdir(parents=True)
        (root / "configs/local-runtime-lock.json").write_text(json.dumps(LOCK))
        result = root / "run"
        with patch.object(LOCAL, "ROOT", root), patch.object(LOCAL, "verify", side_effect=RuntimeError("no Metal")):
            code = LOCAL.main(["verify", "--results", str(result), "--cache", str(root / "cache")])
        self.assertEqual(code, 1)
        state = json.loads((result / "verification.json").read_text())
        self.assertEqual(state["status"], "failed")
        with zipfile.ZipFile(result.with_suffix(".zip")) as archive:
            self.assertEqual(json.loads(archive.read("run/verification.json"))["status"], "failed")

    def test_prepare_success_is_not_reported_as_inference_pass(self):
        root = self.directory / "repo"
        (root / "configs").mkdir(parents=True)
        (root / "configs/local-runtime-lock.json").write_text(json.dumps(LOCK))
        result = root / "run"
        with patch.object(LOCAL, "ROOT", root), patch.object(LOCAL, "prepare", return_value={"files": "ready"}):
            code = LOCAL.main(["prepare", "--results", str(result), "--cache", str(root / "cache")])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads((result / "verification.json").read_text())["status"], "prepared")


if __name__ == "__main__":
    unittest.main()
