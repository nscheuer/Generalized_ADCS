"""Run every numbered GenADCS example once, on its default backend.

These are slow (seconds each), so they carry the ``lessons`` marker, which
the default ``pytest`` run excludes. Run them with::

    python -m pytest GenADCS/tests/examples/test_genadcs_examples.py -m lessons

Each script runs with no arguments (its table-default backend) and
``MPLBACKEND=Agg``. A run must exit 0, print no traceback and print no
``WARNING: ... skipping`` line from an estimator. Three printed numbers are
also checked against loose bounds observed from real runs, because a script
can run cleanly and still be wrong.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = sorted((ROOT / "GenADCS" / "examples" / "genadcs_examples").glob("*.py"))

pytestmark = pytest.mark.lessons

TRACEBACK = re.compile(r"^Traceback \(most recent call last\)", re.MULTILINE)
SKIPPED_UPDATE = re.compile(r"WARNING:.*skipp", re.IGNORECASE)


def run_example(script: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.update(MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    return subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )


def _first(pattern: str, text: str) -> float:
    match = re.search(pattern, text)
    assert match, f"no line matches {pattern!r}:\n{text}"
    return float(match.group(1))


@pytest.mark.parametrize("script", EXAMPLES, ids=lambda p: p.stem)
def test_example_runs(script: Path) -> None:
    start = time.perf_counter()
    done = run_example(script)
    output = done.stdout + "\n" + done.stderr
    assert done.returncode == 0, (
        f"{script.name} exited {done.returncode} after {time.perf_counter() - start:.1f} s:\n"
        + "\n".join(output.strip().splitlines()[-20:])
    )
    assert not TRACEBACK.search(output), f"{script.name} printed a traceback:\n{output}"
    skipped = [line for line in output.splitlines() if SKIPPED_UPDATE.search(line)]
    assert not skipped, (
        f"{script.name}: {len(skipped)} skipped estimator updates, first: {skipped[0]}"
    )


def test_06_final_pointing_error() -> None:
    done = run_example(EXAMPLES[5])
    assert done.returncode == 0, done.stdout + done.stderr
    error = _first(r"final pointing error: ([\d.]+) deg", done.stdout)
    assert 0.0 <= error < 5.0, f"06 final pointing error: {error} deg (observed 1.108 deg)"


def test_12_median_final_error() -> None:
    done = run_example(EXAMPLES[11])
    assert done.returncode == 0, done.stdout + done.stderr
    error = _first(r"median final pointing error: ([\d.]+) deg", done.stdout)
    assert 0.0 <= error < 1.0, f"12 median final pointing error: {error} deg (observed 0.000 deg)"


def test_14_no_failures() -> None:
    done = run_example(EXAMPLES[13])
    assert done.returncode == 0, done.stdout + done.stderr
    failures = _first(r"failures=(\d+)", done.stdout)
    assert failures == 0, f"14 failures: {failures} (observed 0)"
