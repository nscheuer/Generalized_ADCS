"""Generate documentation in a small isolated source tree."""

import os
from pathlib import Path

import pytest

from docs import generate_python_api as api


@pytest.fixture
def guides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    source = tmp_path / "GenADCS" / "backends" / "python"
    root = tmp_path / "docs" / "source" / "backends"
    for name in ("simulate.py", "helpers/time/conversions.py", "helpers/frames/conversions.py"):
        module = source / name
        module.parent.mkdir(parents=True, exist_ok=True)
        module.touch()
    root.mkdir(parents=True)
    (root / "index.rst").write_text("Backend guide\n=============\n", encoding="utf-8")
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api, "SOURCE", source)
    monkeypatch.setattr(api, "OUTPUT", root / "python_reference")
    return root


def test_repeat_generation_keeps_files_and_distinguishes_modules(guides: Path) -> None:
    api.main()
    titles = {
        page.read_text(encoding="utf-8").splitlines()[0]
        for page in api.OUTPUT.rglob("conversions.md")
    }
    assert titles == {"# Time Conversions", "# Frames Conversions"}
    paths = [path for path in guides.rglob("*") if path.is_file()]
    for path in paths:
        # A deliberately old timestamp avoids depending on filesystem resolution.
        os.utime(path, (1000000000, 1000000000))
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths}
    api.main()
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths} == before


def test_regeneration_preserves_guide_prose_and_removes_stale_links(guides: Path) -> None:
    api.main()
    topic = guides / "helpers" / "index.md"
    index = guides / "index.rst"
    for path in (topic, index):
        with path.open("a", encoding="utf-8") as out:
            out.write("\nKeep this paragraph.\n")
    extra = api.OUTPUT / "notes.md"
    extra.write_text("A contributor note.\n", encoding="utf-8")
    (api.SOURCE / "helpers" / "frames" / "conversions.py").unlink()
    (api.SOURCE / "simulate.py").unlink()
    api.main()
    for path in (topic, index):
        assert path.read_text(encoding="utf-8").endswith("Keep this paragraph.\n")
    assert "frames/conversions" not in topic.read_text(encoding="utf-8")
    assert "time/conversions" in topic.read_text(encoding="utf-8")
    assert "python_reference/simulate" not in index.read_text(encoding="utf-8")
    assert not (api.OUTPUT / "helpers" / "frames" / "conversions.md").exists()
    assert extra.read_text(encoding="utf-8") == "A contributor note.\n"


def test_unfinished_navigation_fails_without_removing_text(guides: Path) -> None:
    api.main()
    topic = guides / "helpers" / "index.md"
    original = topic.read_text(encoding="utf-8").replace("<!-- Python module pages: generated end -->", "Keep this paragraph.")
    topic.write_text(original, encoding="utf-8")
    with pytest.raises(ValueError, match="Missing end marker"):
        api.main()
    assert topic.read_text(encoding="utf-8") == original


def test_handwritten_module_page_is_not_overwritten(guides: Path) -> None:
    target = api.OUTPUT / "simulate.md"
    target.parent.mkdir(parents=True)
    target.write_text("# Notes on simulation\n", encoding="utf-8")
    with pytest.raises(ValueError, match="handwritten page"):
        api.main()
    assert target.read_text(encoding="utf-8") == "# Notes on simulation\n"
