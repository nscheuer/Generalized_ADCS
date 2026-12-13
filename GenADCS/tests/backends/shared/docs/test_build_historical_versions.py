"""Media references in archived Sphinx builds."""

from pathlib import Path

import pytest

from docs.build_historical_versions import dedupe_media


@pytest.mark.parametrize(
    ("suffix", "content"),
    [
        (".html", '<img src="_images/orbit(1).svg"><img src="_images/a,b.svg">'),
        (".css", 'a { background: url("_images/orbit(1).svg"), url("_images/a,b.svg"); }'),
        (".js", 'const images = ["_images/orbit(1).svg", "_images/a,b.svg"];'),
        (".json", '["_images/orbit(1).svg", "_images/a,b.svg"]'),
    ],
)
def test_dedupe_media_keeps_unresolved_references(tmp_path: Path, suffix: str, content: str) -> None:
    root = tmp_path / "v1.2.3"
    images = root / "_images"
    figures = root / "_static" / "figures"
    images.mkdir(parents=True)
    figures.mkdir(parents=True)
    for name in ("orbit(1).svg", "a,b.svg", "plain.svg"):
        (images / name).write_bytes(name.encode())
        (figures / name).write_bytes(name.encode())

    # Sphinx quotes punctuation. A separate hand-written link may use it literally.
    page = root / "guide" / "index.html"
    page.parent.mkdir()
    page.write_text(
        '<img src="../_images/orbit%281%29.svg"><img src="../_images/a%2Cb.svg">'
        '<img src="../_images/plain.svg?size=2#top">',
        encoding="utf-8",
    )
    links = root / ("links" + suffix)
    links.write_text(content, encoding="utf-8")

    assert dedupe_media(tmp_path, root.name) == len(b"plain.svg")
    assert page.read_text(encoding="utf-8") == (
        '<img src="../_static/figures/orbit%281%29.svg"><img src="../_static/figures/a%2Cb.svg">'
        '<img src="../_static/figures/plain.svg?size=2#top">'
    )
    assert links.read_text(encoding="utf-8") == content
    assert {p.name for p in images.iterdir()} == {"orbit(1).svg", "a,b.svg"}
