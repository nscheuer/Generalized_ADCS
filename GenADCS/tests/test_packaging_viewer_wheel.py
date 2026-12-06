"""Verify that a built wheel carries the viewer's Godot project and data files.

The viewer runs a Godot project and reads JSON tables that live beside its
Python modules. setuptools ships only ``.py`` files unless ``package-data`` in
pyproject.toml names the rest, so a checkout works while a pip install does
not. These tests build the wheel pip would build and look inside it. Nothing is
installed, and the build writes only below pytest's temporary directory.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
VIEWER_DIR = REPO_ROOT / "GenADCS" / "backends" / "shared" / "viewer"
VIEWER_PREFIX = "GenADCS/backends/shared/viewer/"

# Files outside the Godot project that must travel with the viewer: the asset
# source table read by assets/fetch.py, the pinned viewer release, and the
# Godot licence texts.
VIEWER_DATA_FILES = {
    VIEWER_PREFIX + "assets/sources.json",
    VIEWER_PREFIX + "_viewer_manifest.json",
    VIEWER_PREFIX + "bin/LICENSE-GODOT.txt",
    VIEWER_PREFIX + "bin/COPYRIGHT-GODOT.txt",
}

# File types the viewer may ship. The Godot binary and the textures are
# downloaded at run time, so neither belongs in the wheel.
VIEWER_SUFFIXES = {".py", ".gd", ".gdshader", ".gdshaderinc", ".godot", ".tscn", ".json", ".txt"}


def _godot_project_files() -> set[str]:
    """The checked-in Godot project, minus what Godot regenerates or never loads."""
    project = VIEWER_DIR / "viewer"
    return {
        path.relative_to(REPO_ROOT).as_posix()
        for path in project.rglob("*")
        if path.is_file()
        and path.suffix not in {".uid", ".import"}
        and not path.name.startswith(".")
        and ".godot" not in path.relative_to(project).parts
    }


@pytest.fixture(scope="module")
def wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the wheel from this source tree, as ``pip install .`` would."""
    out = tmp_path_factory.mktemp("wheel")
    # Send setuptools' build/ and *.egg-info to the temporary directory, so the
    # source tree stays untouched and no stale build/lib can leak into the wheel.
    config = out / "dist.cfg"
    config.write_text(
        f"[build]\nbuild_base = {out / 'build'}\n[egg_info]\negg_base = {out}\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps",
         "--wheel-dir", str(out / "dist"), str(REPO_ROOT)],
        cwd=out,
        env={**os.environ, "DIST_EXTRA_CONFIG": str(config)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"pip wheel failed:\n{result.stdout}\n{result.stderr}"
    assert (out / "build").is_dir(), "the build did not use the temporary build directory"
    wheels = list((out / "dist").glob("*.whl"))
    assert len(wheels) == 1, wheels
    return wheels[0]


def test_wheel_contains_viewer_project_and_data_files(wheel: Path) -> None:
    project = _godot_project_files()
    assert VIEWER_PREFIX + "viewer/project.godot" in project
    assert VIEWER_PREFIX + "viewer/main.tscn" in project
    assert all((REPO_ROOT / name).is_file() for name in VIEWER_DATA_FILES)

    with zipfile.ZipFile(wheel) as archive:
        shipped = set(archive.namelist())
    missing = sorted((project | VIEWER_DATA_FILES) - shipped)
    assert not missing, (
        f"{len(missing)} viewer files are missing from the wheel, so a pip install "
        f"cannot start the viewer; add them to package-data in pyproject.toml: {missing}"
    )


def test_wheel_stays_pure_python_without_viewer_binaries(wheel: Path) -> None:
    assert wheel.name.endswith("-py3-none-any.whl"), wheel.name
    with zipfile.ZipFile(wheel) as archive:
        viewer_files = [name for name in archive.namelist() if name.startswith(VIEWER_PREFIX)]
    unexpected = sorted(
        name for name in viewer_files if Path(name).suffix not in VIEWER_SUFFIXES
    )
    assert not unexpected, f"unexpected viewer files in the wheel: {unexpected}"


def test_viewer_finds_its_project_from_the_wheel(wheel: Path, tmp_path: Path) -> None:
    site = tmp_path / "site"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(site)

    script = (
        "import json, GenADCS\n"
        "from GenADCS.backends.shared.viewer.launcher import viewer_project\n"
        "from GenADCS.backends.shared.viewer.assets.atmosphere import ATMOSPHERE_HEIGHT_M\n"
        "from GenADCS.backends.shared.viewer.assets.fetch import load_sources\n"
        "project = viewer_project('Godot')\n"
        "print(json.dumps({\n"
        "    'package': GenADCS.__file__,\n"
        "    'project': None if project is None else str(project),\n"
        "    'has_project_file': project is not None and (project / 'project.godot').is_file(),\n"
        "    'has_main_scene': project is not None and (project / 'main.tscn').is_file(),\n"
        "    'sources': sorted(load_sources()),\n"
        "    'atmosphere_height_m': ATMOSPHERE_HEIGHT_M,\n"
        "}))\n"
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(site),
        "GENADCS_VIEWER_DIR": str(tmp_path / "viewer_cache"),
        "NUMBA_CACHE_DIR": str(tmp_path / "numba_cache"),
    }
    env.pop("ADCS_VIEWER_PROJECT", None)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    seen = json.loads(result.stdout.splitlines()[-1])

    assert Path(seen["package"]).resolve().is_relative_to(site.resolve()), seen["package"]
    assert seen["project"] is not None, "viewer_project() found no bundled Godot project"
    assert seen["has_project_file"] and seen["has_main_scene"]

    # Expected values come from the checked-in data files, not from the wheel.
    sources_file = VIEWER_DIR / "assets" / "sources.json"
    sources = json.loads(sources_file.read_text(encoding="utf-8"))["sources"]
    assert seen["sources"] == sorted(sources)
    profile_file = VIEWER_DIR / "viewer" / "atmosphere_profile.json"
    profile = json.loads(profile_file.read_text(encoding="utf-8"))
    assert seen["atmosphere_height_m"] == profile["height_m"]
