import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class LocalLauncherTests(unittest.TestCase):
    def invoke(self, launcher, exit_code=0):
        with tempfile.TemporaryDirectory() as directory:
            calls = Path(directory) / "calls.txt"
            environment = {
                **os.environ,
                "DAY18_TEST_CALLS": str(calls),
                "DAY18_TEST_EXIT": str(exit_code),
                "BASH_FUNC_python3.12%%": """() {
                    if [ "$1" = "-c" ]; then return 0; fi
                    printf '%s\\n' "$*" >> "$DAY18_TEST_CALLS"
                    return "$DAY18_TEST_EXIT"
                }""",
            }
            result = subprocess.run(["bash", str(ROOT / launcher)], env=environment,
                                    input="", text=True, capture_output=True, timeout=5)
            return result, calls.read_text().splitlines()

    def test_retry_skips_all_preparation(self):
        result, calls = self.invoke("retry-day18.command")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls, ["scripts/local-inference.py verify"])

    def test_retry_keeps_verification_failure_nonzero(self):
        result, calls = self.invoke("retry-day18.command", 7)
        self.assertEqual(result.returncode, 7)
        self.assertEqual(calls, ["scripts/local-inference.py verify"])
        self.assertIn("Verification failed", result.stdout)


if __name__ == "__main__":
    unittest.main()
