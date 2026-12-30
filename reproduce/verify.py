"""Run the quick example, tests, figure/table build and control replays."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env["MPLBACKEND"] = "Agg"
    for args in [
        ["examples/quickstart.py"],
        ["-m", "unittest", "discover", "-s", "tests", "-v"],
        ["reproduce/figures.py"],
        ["reproduce/check_crossings.py"],
    ]:
        print(f"Running {' '.join(args)}", flush=True)
        subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
