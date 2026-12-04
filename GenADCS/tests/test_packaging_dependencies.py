"""Verify that pyproject.toml declares all core runtime dependencies."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
    tomllib = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
GENADCS_DIR = REPO_ROOT / "GenADCS"

# Optional third-party packages imported lazily inside viewer/mesh/video helpers.
OPTIONAL_IMPORTS = {
    "DracoPy",
    "PIL",
    "fast_simplification",
    "imageio_ffmpeg",
    "trimesh",
}


def _normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _load_declared_dependencies() -> set[str]:
    text = PYPROJECT_PATH.read_text(encoding="utf-8")
    if tomllib is not None:
        data = tomllib.loads(text)
        raw_deps = data["project"]["dependencies"]
    else:
        match = re.search(r"dependencies\s*=\s*\[(.*?)\]", text, re.DOTALL)
        assert match is not None, "Could not find dependencies in pyproject.toml"
        raw_deps = re.findall(r'"([^"]+)"', match.group(1))

    declared: set[str] = set()
    for dep in raw_deps:
        pkg = re.split(r"[<>=!~;\s\[]", dep, maxsplit=1)[0]
        if pkg:
            declared.add(_normalize_dist_name(pkg))
    return declared


def _collect_top_level_imports() -> set[str]:
    stdlib = sys.stdlib_module_names
    found: set[str] = set()
    for py_file in GENADCS_DIR.rglob("*.py"):
        rel = py_file.relative_to(GENADCS_DIR)
        if rel.parts[0] in {"tests", "examples"}:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in stdlib and top != "GenADCS":
                        found.add(top)
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    if top not in stdlib and top != "GenADCS":
                        found.add(top)
    return found


def test_pyproject_declares_core_runtime_dependencies() -> None:
    declared = _load_declared_dependencies()
    expected_core = {"numpy", "numba", "scipy", "matplotlib", "h5py", "tqdm"}
    missing_core = expected_core - declared
    assert not missing_core, f"Missing core dependencies in pyproject.toml: {sorted(missing_core)}"

    top_level_imports = _collect_top_level_imports() - OPTIONAL_IMPORTS
    normalized_imports = {_normalize_dist_name(pkg) for pkg in top_level_imports}
    undeclared = normalized_imports - declared
    assert not undeclared, f"Top-level imports missing from pyproject.toml: {sorted(undeclared)}"
