"""Generated pages must expose each goal through the native package that exports it."""

from pathlib import Path

import pytest

from docs import generate_python_api as generator
from GenADCS.backends.python.hardware.ADCS_subsystem import goals


def test_public_goals_have_native_reference_tabs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(generator, "OUTPUT", tmp_path)
    for name in goals.__all__:
        if not name.endswith("Goal"):
            continue
        module = getattr(goals, name).__module__
        relative = Path(*module.split(".")[3:]).with_suffix(".py")
        generator.write_module_page(generator.SOURCE / relative)
        page = (tmp_path / relative.with_suffix(".md")).read_text(encoding="utf-8")
        for backend in ("python", "cpp", "rust"):
            assert page.count(f":sync: {backend}\n") == 1, (name, backend)
        for backend in ("cpp", "rust"):
            assert f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.goals.{name}" in page


def test_absent_export_does_not_get_a_native_tab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(generator, "ROOT", tmp_path)
    source = tmp_path / "local_goal.py"
    source.write_text("class LocalGoal:\n    pass\n", encoding="utf-8")
    native = tmp_path / "rust"
    native.mkdir()
    (native / "__init__.py").write_text("from ._native import OtherGoal\n", encoding="utf-8")
    assert generator.native_class_docs(source, native / source.name) == ""
