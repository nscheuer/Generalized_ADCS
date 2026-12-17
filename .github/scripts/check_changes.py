"""Report formatting and lint diagnostics on lines added to a Git base."""

from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
RUST = Path("GenADCS/backends/rust")
CPP = {".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx", ".h"}
PYTHON = {".py", ".pyi"}


def run(*command: str, source: str | None = None, lint: bool = False) -> str:
    """Ruff and Pyright return 1 for findings. All tool failures must stop CI."""
    result = subprocess.run(command, check=False, text=True, input=source, stdout=subprocess.PIPE)
    if result.returncode and not (lint and result.returncode == 1):
        print(result.stdout, file=sys.stderr)
        result.check_returncode()
    return result.stdout


def additions(base: str) -> dict[Path, set[int]]:
    """Use Git's new-side hunk ranges. Deletions have no added lines."""
    diff = (
        "git",
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--no-color",
        "--no-renames",
        "--diff-filter=AM",
    )
    files = run(*diff, "--name-only", "-z", base, "--").split("\0")
    changes: dict[Path, set[int]] = {}
    for name in files:
        path = Path(name)
        if path.suffix not in PYTHON | CPP | {".rs"} or path.is_symlink():
            continue
        patch = run(*diff, "--unified=0", base, "--", f":(literal){name}")
        lines: set[int] = set()
        for start, count in re.findall(r"^@@ -[\d,]+ \+(\d+)(?:,(\d+))? @@", patch, re.MULTILINE):
            lines.update(range(int(start), int(start) + int(count or 1)))
        if lines:
            changes[path] = lines
    return changes


def formatting(path: Path, lines: set[int]) -> set[str]:
    """Compare formatter output in memory, without writing to the checkout."""
    if path.suffix in PYTHON:
        tool = ("ruff", "format", "--stdin-filename", str(path), "-")
    elif path.suffix in CPP:
        tool = ("clang-format", "--assume-filename=" + str(path))
    else:
        tool = ("rustfmt", "--config-path", "rustfmt.toml", "--config", "skip_children=true")
    source = path.read_text(encoding="utf-8")
    formatted = run(*tool, source=source)
    if source == formatted:
        return set()
    before = source.splitlines(keepends=True)
    after = formatted.splitlines(keepends=True)
    reports: set[str] = set()
    formatter = "ruff format" if path.suffix in PYTHON else tool[0]
    edits = difflib.SequenceMatcher(None, before, after, autojunk=False)
    for kind, start, end, _, _ in edits.get_opcodes():
        if kind == "equal":
            continue
        # An inserted blank line has no source span. Check the adjacent lines.
        affected = range(start + 1, end + 1) if end > start else (start, start + 1)
        touched = lines.intersection(affected)
        if touched:
            reports.add(f"{path}:{min(touched)} run {formatter}")
    return reports


def lint_sources(changes: dict[Path, set[int]]) -> set[str]:
    reports: set[str] = set()

    def report(file: str, line: int, message: str) -> None:
        source = Path(file).resolve()
        if source.is_relative_to(ROOT):
            path = source.relative_to(ROOT)
            if line in changes.get(path, ()):
                reports.add(f"{path}:{line} {message}")

    python = [str(path.absolute()) for path in changes if path.suffix in PYTHON]
    if python:
        checks = run("ruff", "check", "--output-format=json", "--", *python, lint=True)
        for finding in json.loads(checks):
            report(
                finding["filename"],
                finding["location"]["row"],
                f"{finding['code']} {finding['message']}",
            )

    # Check the strict project paths. Native shims need compiled extensions.
    typed = [
        p
        for p in python
        if Path(p).is_relative_to(ROOT / "GenADCS/backends/python")
        or Path(p).is_relative_to(ROOT / "GenADCS/tests")
    ]
    if typed:
        types = run("pyright", "--pythonpath", sys.executable, "--outputjson", *typed, lint=True)
        result = json.loads(types)
        if result["summary"]["filesAnalyzed"] == 0:
            raise RuntimeError("Pyright did not analyze any requested source")
        for finding in result["generalDiagnostics"]:
            if finding["severity"] in ("warning", "error"):
                report(
                    finding["file"],
                    finding["range"]["start"]["line"] + 1,
                    f"Pyright {finding['message']}",
                )

    if any(path.suffix == ".rs" for path in changes):
        # Clippy denies some legacy findings by default. Collect them as JSON
        # warnings, then fail on every warning that starts on an added line.
        output = run(
            "cargo",
            "clippy",
            "--manifest-path",
            str(RUST / "Cargo.toml"),
            "--workspace",
            "--all-targets",
            "--locked",
            "--no-deps",
            "--message-format=json",
            "--",
            "--cap-lints",
            "warn",
        )
        for entry in output.splitlines():
            event = json.loads(entry)
            if event["reason"] != "compiler-message":
                continue
            diagnostic = event["message"]
            if diagnostic["level"] != "warning":
                continue
            for span in diagnostic["spans"]:
                if span["is_primary"]:
                    report(
                        str(RUST / span["file_name"]),
                        span["line_start"],
                        f"Clippy {diagnostic['message']}",
                    )
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="base commit to compare against the checkout")
    base = run(
        "git", "rev-parse", "--verify", "--end-of-options", parser.parse_args().base + "^{commit}"
    ).strip()
    changes = additions(base)
    print(f"Checking {len(changes)} changed source files", flush=True)
    reports = lint_sources(changes)
    for path, lines in changes.items():
        reports.update(formatting(path, lines))
    for message in sorted(reports):
        print(message)
    return int(bool(reports))


if __name__ == "__main__":
    sys.exit(main())
