"""Tiny synthetic archives exercise the release checks without building code."""

import io
import runpy
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import pytest

CHECKER = Path(__file__).resolve().parents[4] / ".github/scripts/check_candidate.py"
if sys.version_info < (3, 11):
    pytest.skip("the distribution workflow uses tomllib", allow_module_level=True)
audit = runpy.run_path(str(CHECKER))["audit"]
Candidate = tuple[Path, Path]


PROJECT = """[project]
name = "GenADCS"
version = "1.0.0"
requires-python = ">=3.10"
license = "MIT"
"""
METADATA = b"Name: GenADCS\nVersion: 1.0.0\nRequires-Python: >=3.10\nLicense-Expression: MIT\n"
INIT = "GenADCS/__init__.py"
LEAPS = "GenADCS/backends/shared/leap_seconds.inc"
TABLE = b"{2441317.5, 10.0},\n"
MODULES = ["GenADCS/backends/cpp/_state", "GenADCS/backends/rust/_simulate"]
LINUX = "manylinux_2_28_x86_64.manylinux_2_34_x86_64"
WIN = "win_amd64"
MAC = "macosx_14_0_arm64"


@pytest.fixture
def candidate(tmp_path: Path) -> Candidate:
    project = tmp_path / "pyproject.toml"
    project.write_text(PROJECT, encoding="utf8")
    table = tmp_path / LEAPS
    table.parent.mkdir(parents=True)
    table.write_bytes(TABLE)
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "dist-source").mkdir()
    files = {
        "pyproject.toml": PROJECT.encode(),
        "PKG-INFO": METADATA,
        INIT: b"source",
        LEAPS: TABLE,
        "GenADCS/backends/cpp/CMakeLists.txt": b"pybind11_add_module(_state file.cpp)",
        "GenADCS/backends/rust/Cargo.toml": b'[lib]\nname="_simulate"\ncrate-type=["cdylib"]',
    }
    with tarfile.open(dist / "dist-source" / "genadcs-1.0.0.tar.gz", "w:gz") as archive:
        for name, data in files.items():
            entry = tarfile.TarInfo("genadcs-1.0.0/" + name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    return dist, project


def wheel(
    dist: Path,
    target: str,
    *,
    tag: str | None = None,
    abi: str = "cp312",
    metadata: bytes = METADATA,
    code: bytes = b"source",
    leaps: bytes | None = TABLE,
    repaired: bool = False,
    modules: list[str] = MODULES,
) -> None:
    dist = dist / ("dist-" + target)
    dist.mkdir()
    prefix = "genadcs-1.0.0.dist-info/"
    with zipfile.ZipFile(dist / f"genadcs-1.0.0-cp312-{abi}-{target}.whl", "w") as archive:
        tags = "".join(f"Tag: cp312-{abi}-{p}\n" for p in (tag or target).split("."))
        archive.writestr(prefix + "WHEEL", "Root-Is-Purelib: false\n" + tags)
        archive.writestr(prefix + "METADATA", metadata)
        archive.writestr(prefix + "RECORD", b"fixture")
        if repaired:
            archive.writestr(prefix + "DELVEWHEEL", b"Version: 1.13.4\n")
        archive.writestr(INIT, code)
        if leaps is not None:
            archive.writestr(LEAPS, leaps)
        suffix = {WIN: ".cp312-win_amd64.pyd", LINUX: ".cpython-312-x86_64-linux-gnu.so"}
        for name in modules:
            archive.writestr(name + suffix.get(target, ".cpython-312-darwin.so"), b"fixture")


def test_complete_set(candidate: Candidate) -> None:
    dist, project = candidate
    for platform in (WIN, MAC, LINUX):
        wheel(dist, platform)
    audit(dist, project)


@pytest.mark.parametrize(
    ("target", "kwargs", "error"),
    [
        (MAC, {"tag": WIN}, "tags and filename"),
        (MAC, {"code": b"changed"}, "payload drift"),
        (MAC, {"leaps": None}, "leap_seconds.inc"),
        (MAC, {"leaps": b"wrong"}, "leap_seconds.inc"),
        (MAC, {"metadata": METADATA.replace(b"1.0.0", b"0.3.0")}, "Version differs"),
        (MAC, {"metadata": METADATA.replace(b"3.10", b"3.11")}, "Requires-Python differs"),
        (MAC, {"metadata": METADATA + b"Requires-Dist: fake\n"}, "Dependency drift"),
        (MAC, {"modules": MODULES[:1]}, "rust extensions"),
        (MAC, {"abi": "cp311"}, "Unexpected ABI"),
        ("macosx_26_0_arm64", {}, "excludes macOS"),
        ("macosx_14_0_x86_64", {}, "Unexpected platform"),
        (None, {}, "Expected one artifact"),
    ],
)
def test_invalid_artifact(
    candidate: Candidate, target: str | None, kwargs: dict[str, Any], error: str
) -> None:
    dist, project = candidate
    wheel(dist, WIN)
    wheel(dist, LINUX)
    if target:
        wheel(dist, target, **kwargs)
    with pytest.raises(ValueError, match=error):
        audit(dist, project)


def test_two_mac_artifacts(candidate: Candidate) -> None:
    dist, project = candidate
    for platform in (LINUX, WIN, MAC, "macosx_13_0_arm64"):
        wheel(dist, platform)
    with pytest.raises(ValueError, match="Expected one artifact"):
        audit(dist, project)


def test_checkout_disagrees_with_source(candidate: Candidate) -> None:
    dist, project = candidate
    for target in (WIN, LINUX, MAC):
        wheel(dist, target)
    project.write_text(PROJECT.replace("1.0.0", "1.0.1"), encoding="utf8")
    with pytest.raises(ValueError, match="Wrong sdist name or version"):
        audit(dist, project)


def test_same_name_in_two_artifacts(candidate: Candidate) -> None:
    from shutil import copyfile

    dist, project = candidate
    wheel(dist, LINUX)
    wheel(dist, WIN)
    copy = dist / "dist-another"
    copy.mkdir()
    original = next((dist / ("dist-" + WIN)).glob("*.whl"))
    copyfile(original, copy / original.name)
    with pytest.raises(ValueError, match="Expected one each"):
        audit(dist, project)


def test_extra_payload(candidate: Candidate) -> None:
    dist, project = candidate
    for target in (WIN, LINUX, MAC):
        wheel(dist, target)
    (dist / "dist-source" / "other").write_bytes(b"extra")
    with pytest.raises(ValueError, match="Expected one file"):
        audit(dist, project)


def test_windows_repair_only(candidate: Candidate) -> None:
    dist, project = candidate
    wheel(dist, LINUX)
    wheel(dist, MAC)
    repair = b"""

# start delvewheel patch
def _delvewheel_patch_1_13_4():
    import os
    if os.path.isdir(libs_dir := os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, 'genadcs.libs'))):
        os.add_dll_directory(libs_dir)


_delvewheel_patch_1_13_4()
del _delvewheel_patch_1_13_4
# end delvewheel patch

"""
    wheel(dist, WIN, code=repair + b"source", repaired=True)
    audit(dist, project)


def test_windows_repair_cannot_hide_other_changes(candidate: Candidate) -> None:
    dist, project = candidate
    wheel(dist, LINUX)
    wheel(dist, MAC)
    wheel(
        dist,
        WIN,
        code=b"# start delvewheel patch\nchanged\n# end delvewheel patch\nsource",
        repaired=True,
    )
    with pytest.raises(ValueError, match="Unexpected Windows DLL bootstrap"):
        audit(dist, project)


def test_source_and_wheels_share_stale_table(candidate: Candidate) -> None:
    dist, project = candidate
    for target in (WIN, LINUX, MAC):
        wheel(dist, target)
    (project.parent / LEAPS).write_bytes(TABLE + b"{2441499.5, 11.0},\n")
    with pytest.raises(ValueError, match="leap_seconds.inc"):
        audit(dist, project)


def test_source_and_wheels_both_omit_table(candidate: Candidate) -> None:
    dist, project = candidate
    for target in (WIN, LINUX, MAC):
        wheel(dist, target, leaps=None)
    path = next((dist / "dist-source").glob("*.tar.gz"))
    with (
        tarfile.open(path, "r:gz") as source,
        tarfile.open(path.with_suffix(".tmp"), "w:gz") as out,
    ):
        for member in source:
            if not member.name.endswith(LEAPS):
                out.addfile(member, source.extractfile(member))
    path.with_suffix(".tmp").replace(path)
    with pytest.raises(ValueError, match="leap_seconds.inc"):
        audit(dist, project)
