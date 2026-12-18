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
