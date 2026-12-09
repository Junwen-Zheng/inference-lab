import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "deploy/local-k8s/install-packages.sh"
STUB = r'''
import json
import os
from pathlib import Path
import sys

log = Path(os.environ["APT_TEST_LOG"])
events = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
command = Path(sys.argv[0]).name
args = sys.argv[1:]
event = {"command": command, "args": args,
         "frontend": os.environ.get("DEBIAN_FRONTEND")}
code = 0
if command == "apt-get":
    operation = "update" if "update" in args else "install"
    event["operation"] = operation
    previous = sum(item.get("operation") == operation for item in events)
    outcomes = json.loads(os.environ["APT_TEST_OUTCOMES"]).get(operation, [0])
    code = outcomes[min(previous, len(outcomes) - 1)]
with log.open("a") as output:
    output.write(json.dumps(event) + "\n")
sys.exit(code)
'''


class AptInstallTests(unittest.TestCase):
    def run_helper(self, outcomes, packages=("python3", "libstdc++6")):
        with tempfile.TemporaryDirectory(dir="/tmp") as temporary:
            directory = Path(temporary)
            binary = directory / "bin"
            binary.mkdir()
            for name in ("apt-get", "rm", "sleep"):
                path = binary / name
                path.write_text(f"#!{sys.executable}\n{STUB}")
                path.chmod(0o755)
            log = directory / "commands.jsonl"
            environment = {**os.environ, "PATH": str(binary),
                           "APT_TEST_LOG": str(log),
                           "APT_TEST_OUTCOMES": json.dumps(outcomes)}
            result = subprocess.run(["/bin/sh", str(HELPER), *packages],
                                    env=environment, text=True, capture_output=True, timeout=10)
            events = [json.loads(line) for line in log.read_text().splitlines()]
            return result, events

    def operations(self, events):
        return [event.get("operation", event["command"]) for event in events]

    def test_mirror_failure_refreshes_indexes_before_retrying(self):
        result, events = self.run_helper({"update": [100, 0]})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.operations(events),
                         ["rm", "update", "sleep", "rm", "update", "install", "rm"])
        self.assertEqual([event["args"] for event in events if event["command"] == "sleep"],
                         [["5"]])
        for event in events:
            if event["command"] == "rm":
                self.assertEqual(event["args"][0], "-rf")
                self.assertTrue(event["args"][1:])
                self.assertTrue(all(path.startswith("/var/lib/apt/lists/")
                                    for path in event["args"][1:]))

    def test_update_failure_stops_after_three_attempts(self):
        result, events = self.run_helper({"update": [100]})
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.operations(events),
                         ["rm", "update", "sleep", "rm", "update", "sleep", "rm", "update"])
        self.assertEqual([event["args"] for event in events if event["command"] == "sleep"],
                         [["5"], ["10"]])

    def test_install_failure_repeats_update_with_fresh_indexes(self):
        result, events = self.run_helper({"install": [100, 0]})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.operations(events),
                         ["rm", "update", "install", "sleep", "rm", "update", "install", "rm"])

    def test_permanent_install_failure_does_not_become_success(self):
        result, events = self.run_helper({"install": [100]})
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.operations(events),
                         ["rm", "update", "install", "sleep", "rm", "update", "install",
                          "sleep", "rm", "update", "install"])

    def test_success_preserves_packages_and_strict_acquisition_options(self):
        packages = ("python3", "libstdc++6", "package=1:2.3", "literal * argument")
        result, events = self.run_helper({}, packages)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.operations(events), ["rm", "update", "install", "rm"])
        update, install = (event for event in events if event["command"] == "apt-get")
        self.assertIn("Acquire::By-Hash=force", update["args"])
        self.assertIn("Acquire::http::No-Cache=true", update["args"])
        self.assertIn("--error-on=any", update["args"])
        for event in (update, install):
            self.assertIn("Acquire::Retries=2", event["args"])
            self.assertIn("Acquire::http::Timeout=20", event["args"])
            self.assertIn("Acquire::https::Timeout=20", event["args"])
        self.assertEqual(install["frontend"], "noninteractive")
        self.assertEqual(install["args"][-len(packages):], list(packages))
        self.assertIn("--no-install-recommends", install["args"])
        self.assertIn("-y", install["args"])


if __name__ == "__main__":
    unittest.main()
