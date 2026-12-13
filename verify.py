"""Run both test suites and notebook sync check from any working directory."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(cmd: list[str], label: str) -> None:
    print(f"\n== {label} ==", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    for project in ("deep-past-akkadian", "nvidia-nemotron-reasoning"):
        run(
            [sys.executable, "-m", "unittest", "discover", "-s", f"{project}/tests", "-v"],
            project,
        )
    run(
        [sys.executable, "deep-past-akkadian/notebooks/sync.py", "--check"],
        "v6.4 notebook sync check",
    )
