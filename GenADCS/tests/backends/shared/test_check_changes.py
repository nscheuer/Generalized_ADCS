"""The source checks must distinguish new diagnostics from existing ones."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

CHECKER = Path(__file__).resolve().parents[4] / ".github/scripts/check_changes.py"


@pytest.mark.skipif(shutil.which("ruff") is None, reason="needs the Ruff development dependency")
def test_changed_lines_only(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    def check() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(CHECKER), "HEAD"],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            check=False,
        )

    git("init", "-q")
    path = tmp_path / "existing file.py"
    old = "import os\n\nlegacy   = 1\n"
    path.write_text(old + "gone = 0\n", encoding="utf-8")
    git("add", path.name)
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "base")

    path.write_text(old + "fresh = 2\n", encoding="utf-8")
    clean = check()
    assert clean.returncode == 0, clean.stdout + clean.stderr

    bad = old + "fresh  = unknown\n"
    path.write_text(bad, encoding="utf-8")
    result = check()
    assert result.returncode == 1, result.stdout + result.stderr
    assert "existing file.py:4 F821" in result.stdout
    assert "existing file.py:4 run ruff format" in result.stdout
    assert "F401" not in result.stdout
    assert path.read_text(encoding="utf-8") == bad

    path.write_text(old, encoding="utf-8")
    added = tmp_path / "new.py"
    added.write_text("import sys\n", encoding="utf-8")
    git("add", added.name)
    result = check()
    assert result.returncode == 1
    assert "new.py:1 F401" in result.stdout
    assert "existing file.py:" not in result.stdout
