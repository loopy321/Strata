"""CPU-only process regression for ``server.py --models`` lifeline cleanup.

The child is a temporary Python executable, not a Strata engine.  The test
proves that a SIGKILL of the models host does not leave its owned child alive,
and that a fresh host can preload a fresh child afterwards.
"""

import json
import os
import signal
import site
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LINUX = sys.platform.startswith("linux")

FAKE_ENGINE = """\
#!/usr/bin/env python3
import json
import os
import sys
import time

record = os.environ["SMM_FAKE_RECORD"]
data = {
    "pid": os.getpid(),
    "ppid": os.getppid(),
    "argv": sys.argv,
    "marker": os.environ.get("SMM_FAKE_MARKER"),
}
tmp = record + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(data, f)
    f.flush()
    os.fsync(f.fileno())
os.replace(tmp, record)
print("READY 4096 stop", flush=True)
while True:
    time.sleep(60)
"""


@unittest.skipUnless(LINUX, "PR_SET_PDEATHSIG regression is Linux-only")
class ModelHostRestart(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="strata-model-host-restart-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fake = self.root / "fake-engine"
        self.fake.write_text(FAKE_ENGINE, encoding="utf-8")
        self.fake.chmod(0o700)
        (self.root / "tokenizer").mkdir()
        tokens = {chr(i): i - 32 for i in range(32, 127)}
        (self.root / "tokenizer" / "vocab.json").write_text(json.dumps(tokens), encoding="utf-8")
        (self.root / "tokenizer" / "merges.txt").write_text("a b", encoding="utf-8")
        (self.root / "tokenizer" / "token_type.json").write_text(
            json.dumps([0] * len(tokens)), encoding="utf-8"
        )
        self.record = self.root / "child.json"
        self.marker = "smm-model-host-restart-owned-fake"
        config = {
            "exe": str(self.fake),
            "cwd": str(self.root),
            "tokenizer": str(self.root / "tokenizer"),
            "model_name": "fast",
            "args": ["--max-context", "4096"],
            "env": {
                "SMM_FAKE_RECORD": str(self.record),
                "SMM_FAKE_MARKER": self.marker,
            },
        }
        (self.root / "fast.json").write_text(json.dumps(config), encoding="utf-8")
        (self.root / "models.json").write_text(json.dumps({
            "models": [{"config": "fast.json"}],
            "default": "fast",
            "auto_swap": True,
        }), encoding="utf-8")
        self.hosts = []

    def _start_host(self):
        env = {**os.environ, "HOME": str(self.root), "PYTHONPATH": str(ROOT), "PYTHONUSERBASE": site.getuserbase(),
               "XDG_STATE_HOME": str(self.root / "state"), "XDG_CACHE_HOME": str(self.root / "cache"),
               "XDG_CONFIG_HOME": str(self.root / "config"), "XDG_DATA_HOME": str(self.root / "data")}
        log = self.root / f"host-{len(self.hosts)}.log"
        with log.open("w") as output:
            proc = subprocess.Popen([
                sys.executable,
                str(ROOT / "serve" / "server.py"),
                "--engine", "strata",
                "--models", str(self.root / "models.json"),
                "--host", "127.0.0.1",
                "--port", "0",
                "--strict-model",
                "--offline",
            ], cwd=str(self.root), env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
        self.hosts.append(proc)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            lines = log.read_text(encoding="utf-8").splitlines()
            ready = next((line for line in lines if line.startswith("ready: http://")), None)
            if ready is not None:
                return proc, ready
            if proc.poll() is not None:
                break
            time.sleep(0.05)
        self.fail(f"models host did not become ready (rc={proc.returncode}):\n{log.read_text()}")

    def _child_record(self):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if self.record.exists():
                return json.loads(self.record.read_text(encoding="utf-8"))
            time.sleep(0.05)
        self.fail("fake child did not write its ownership record")

    @staticmethod
    def _proc_state(pid):
        try:
            raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        except (FileNotFoundError, ProcessLookupError):
            return None
        return raw.rsplit(")", 1)[1].split()[0]

    def _assert_child_stopped(self, pid):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            state = self._proc_state(pid)
            if state in (None, "Z"):
                return
            time.sleep(0.05)
        self.fail(f"owned fake still active: {pid} state={self._proc_state(pid)}")

    def _kill_host(self, proc):
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)

    def tearDown(self):
        for proc in self.hosts:
            self._kill_host(proc)
        super().tearDown()

    def test_sigkill_stops_owned_engine_and_relaunches_fresh_child(self):
        first, ready = self._start_host()
        first_info = self._child_record()
        self.assertEqual(first_info["ppid"], first.pid)
        self.assertEqual(first_info["marker"], self.marker)
        self.assertEqual(first_info["argv"][0], str(self.fake))
        self.assertIn("--serve", first_info["argv"])
        self.assertIn("loaded: fast", ready)

        self._kill_host(first)
        self._assert_child_stopped(first_info["pid"])

        self.record.unlink()
        second, _ = self._start_host()
        second_info = self._child_record()
        self.assertEqual(second_info["ppid"], second.pid)
        self.assertEqual(second_info["marker"], self.marker)
        self.assertEqual(second_info["argv"][0], str(self.fake))
        self.assertNotEqual(second_info["pid"], first_info["pid"])
        self._kill_host(second)
        self._assert_child_stopped(second_info["pid"])


if __name__ == "__main__":
    unittest.main()
