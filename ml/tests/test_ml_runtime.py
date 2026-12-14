"""Keep the native ML ABI and dependency-update safety policy under test."""
import json
import os
import pathlib
import subprocess
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[2]


class MLRuntimeTests(unittest.TestCase):
    def test_tested_abi_pair_and_update_guards_are_preserved(self):
        requirements = (ROOT / "requirements.txt").read_text().splitlines()
        self.assertIn("tensorflow-cpu==2.21.0", requirements)
        self.assertIn("numpy==1.26.4", requirements)
        config = json.loads((ROOT / "renovate.json").read_text())
        self.assertFalse(config["ignoreTests"])
        self.assertFalse(config["platformAutomerge"])
        self.assertIn("tensorflow-cpu", config["ignoreDeps"])
        self.assertIn("numpy", config["ignoreDeps"])

    def test_native_policy_value_inference_does_not_crash(self):
        # Isolate native ABI crashes so the failure includes a useful exit code.
        script = """
import sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except ImportError:
    pass
sys.path.insert(0, 'ml')
import numpy as np
import train
model = train.build_model()
policy, value = model(np.zeros((1, 8, 8, train.PLANES), dtype=np.float32), training=False)
assert tuple(policy.shape) == (1, train.POLICY_SIZE)
assert tuple(value.shape) == (1, 1)
assert np.isfinite(policy.numpy()).all() and np.isfinite(value.numpy()).all()
"""
        result = subprocess.run(
            [sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=60,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "TF_CPP_MIN_LOG_LEVEL": "3"},
        )
        self.assertEqual(result.returncode, 0, f"native inference exited {result.returncode}:\n{result.stderr}")


if __name__ == "__main__":
    unittest.main()
