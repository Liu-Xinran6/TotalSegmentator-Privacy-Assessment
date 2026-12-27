"""Run original CPU-only synthetic unit tests, each in a separate process."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent / "experiments"
versions = sorted(p.name for p in ROOT.iterdir() if p.is_dir())
chosen = sys.argv[1:] or versions
if any(v not in versions for v in chosen):
    raise SystemExit("Known versions: " + ", ".join(versions))
env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
env.pop("PYTHONPATH", None)
failed = []
for name in chosen:
    d = ROOT / name
    args = ["discover", "-s", "tests", "-v"] if (d / "tests").is_dir() else ["-v", "test_diagnostic" if name == "D1_gradient_diagnostic_v1" else "test_prepare"]
    print("\n=== " + name + " ===", flush=True)
    if subprocess.run([sys.executable, "-m", "unittest", *args], cwd=d, env=env).returncode:
        failed.append(name)
print("Failed versions:", failed)
raise SystemExit(bool(failed))
