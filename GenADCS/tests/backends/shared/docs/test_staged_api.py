"""Build the Python API without writing into the documentation sources."""

from pathlib import Path

import pytest

from docs import generate_python_api as api


def test_api_build_leaves_sources_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "checkout"
    docs = root / "docs" / "source"
    backend = root / "GenADCS" / "backends" / "python"
    monkeypatch.setattr(api, "ROOT", root)
    monkeypatch.setattr(api, "SOURCE", backend)
    for path in (backend, docs / "backends", docs / "_static", root / "GenADCS" / "examples"):
        path.mkdir(parents=True)
    (docs / "backends" / "index.rst").write_text("API\n===\n", encoding="utf-8")
    module = backend / "example.py"
    module.touch()
    before = {p: p.read_bytes() for p in docs.rglob("*") if p.is_file()}

    cache = tmp_path / "doctrees"
    output = api.stage_sources(cache) / "backends"
    page = output / "python_reference" / "example.md"
    assert "GenADCS.backends.python.example" in page.read_text(encoding="utf-8")
    assert "python_reference/example" in (output / "index.rst").read_text(encoding="utf-8")

    # Renaming a module must also remove the previous page and link.
    module.rename(backend / "new_name.py")
    assert api.stage_sources(cache) / "backends" == output
    assert not page.exists()
    assert "python_reference/example" not in (output / "index.rst").read_text(encoding="utf-8")
    assert before == {p: p.read_bytes() for p in docs.rglob("*") if p.is_file()}


def test_navigation_preserves_guide_text_and_labels_duplicate_module_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = tmp_path / "src"
    monkeypatch.setattr(api, "SOURCE", backend)
    root = tmp_path / "docs" / "source" / "backends"
    root.mkdir(parents=True)
    index = root / "index.rst"
    index.write_text(
        "API\n===\n\n.. Auto-discovered API pages\n\n   old_entry\n\n"
        ".. End auto-discovered API pages\n\nMore information.\n",
        encoding="utf-8",
    )
    topic = root / "helpers" / "index.md"
    topic.parent.mkdir()
    topic.write_text(
        "# Helpers\n\n<!-- Python module pages: generated start -->\nold_entry\n"
        "<!-- Python module pages: generated end -->\n\nA handwritten note.\n",
        encoding="utf-8",
    )
    for category in ("time", "quaternion"):
        module = backend / "helpers" / category / "conversions.py"
        module.parent.mkdir(parents=True)
        module.touch()
    # Stage a minimal checkout, so the generator determines the page labels.
    monkeypatch.setattr(api, "ROOT", tmp_path)
    (tmp_path / "GenADCS" / "examples").mkdir(parents=True)
    (root.parent / "_static").mkdir()
    staged = api.stage_sources(tmp_path / "build") / "backends"
    guide = (staged / "helpers" / "index.md").read_text(encoding="utf-8")
    home = (staged / "index.rst").read_text(encoding="utf-8")
    assert "A handwritten note." in guide and "More information." in home
    assert "old_entry" not in guide + home
    for category in ("time", "quaternion"):
        title = f"{category.title()} Conversions"
        assert title in guide
        page = staged / "python_reference" / "helpers" / category / "conversions.md"
        assert page.read_text(encoding="utf-8").startswith(f"# {title}\n")


def test_incomplete_navigation_marker_raises(tmp_path: Path) -> None:
    path = tmp_path / "guide.md"
    text = "# Guide\n\n<!-- start -->\nMore information.\n"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="Missing navigation end marker"):
        api.remove_navigation(path, "<!-- start -->", "<!-- end -->")
    assert path.read_text(encoding="utf-8") == text
