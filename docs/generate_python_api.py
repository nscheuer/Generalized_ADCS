"""Generate one Sphinx page for every Python backend module."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "GenADCS" / "backends" / "python"
OUTPUT = ROOT / "docs" / "source" / "backends" / "python_reference"

BACKENDS = ("python", "cpp", "rust")


def module_name(path: Path) -> str:
    return ".".join(("GenADCS", "backends", "python", *path.relative_to(SOURCE).with_suffix("").parts))


def title_for(path: Path) -> str:
    words = path.stem.replace("_", " ").split()
    return " ".join(word.upper() if word.lower() in {"srp", "obc", "gnss", "ekf", "ukf", "srukf", "mrp", "dcm", "j2", "j3", "j4", "j5", "j6"}
                    else word.capitalize() for word in words)


def _write_changed(path: Path, text: str) -> None:
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


START = "<!-- Python module pages: generated start -->"
END = "<!-- Python module pages: generated end -->"
ROOT_START = ".. Auto-discovered API pages"
ROOT_END = ".. End auto-discovered API pages"
GENERATED = "The API below is generated from the module and function docstrings, including any equations they contain."


def _is_generated(page: Path) -> bool:
    lines = page.read_text(encoding="utf-8").splitlines()
    return len(lines) >= 5 and lines[2].startswith("`GenADCS.backends.python.") and lines[4] == GENERATED


def write_module_page(source: Path, title: str) -> None:
    target = OUTPUT / source.relative_to(SOURCE).with_suffix(".md")
    if target.exists() and not _is_generated(target):
        raise ValueError(f"Refusing to overwrite a handwritten page at {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    module = module_name(source)
    text = f"# {title}\n\n`{module}`\n\n"
    text += "The API below is generated from the module and function docstrings, including any equations they contain.\n\n"
    if module == "GenADCS.backends.python.simulate":
        text += ("`model_satellite` describes the hardware assumed by the controller and estimators. "
                 "Use `estimator_models` to override it for individual estimators. "
                 "See {ref}`the model satellite <model-satellite>`.\n\n")
    elif module == "GenADCS.backends.python.simulate_constellation":
        text += ("Pass one shared model to `model_satellites` or one model per state. "
                 "A `None` entry uses that satellite's actual hardware. "
                 "See {ref}`the model satellite <model-satellite>`.\n\n")
    text += "## API\n\n::::{tab-set}\n\n"
    relative = source.relative_to(SOURCE)
    for backend in BACKENDS:
        counterpart = ROOT / "GenADCS" / "backends" / backend / relative
        if not counterpart.is_file():
            continue
        backend_module = module.replace(".python.", f".{backend}.", 1)
        text += (f":::{{tab-item}} {'C++' if backend == 'cpp' else backend.capitalize()}\n"
                 f":sync: {backend}\n\n"
                 "```{eval-rst}\n"
                 f".. automodule:: {backend_module}\n"
                 "   :members:\n"
                 "   :undoc-members: false\n"
                 "   :show-inheritance:\n"
                 "   :no-index:\n"
                 "```\n\n:::\n\n")
    text += "::::\n"
    _write_changed(target, text)


def topic_for(source: Path) -> Path:
    parts = source.relative_to(SOURCE).parts
    if len(parts) == 1:
        return OUTPUT.parent / "index.rst"
    category = OUTPUT.parent / parts[0]
    candidates = [p for p in category.rglob("*.md") if OUTPUT not in p.parents] if category.exists() else []
    names = [*parts[:-1], source.stem]
    matches = [p for p in candidates if p.stem != "index" and p.stem in names]
    if matches:
        return max(matches, key=lambda p: (names.index(p.stem), len(p.parts)))
    return category / "index.md"


def _update_navigation(path: Path, block: str, *, root: bool = False) -> None:
    """Replace only the generated block, preserving the rest of the guide."""
    start, end = (ROOT_START, ROOT_END) if root else (START, END)
    text = path.read_text(encoding="utf-8")
    before, marker, rest = text.partition(start)
    if marker:
        _, closed, after = rest.partition(end)
        if not closed:
            raise ValueError(f"Missing end marker for generated navigation in {path}")
        if not block:
            before = before.rstrip() + "\n"
            after = after.removeprefix("\n")
        text = before + block + after
    elif block:
        text = text.rstrip() + "\n\n" + block + "\n"
    _write_changed(path, text)


def write_topic_navigation(topics: dict[Path, list[Path]], titles: dict[Path, str]) -> None:
    root_index = OUTPUT.parent / "index.rst"
    root_text = root_index.read_text(encoding="utf-8").split(ROOT_START)[0]
    root_entries: list[Path] = []
    for topic, pages in topics.items():
        if topic == root_index:
            root_entries.extend(pages)
            continue
        if not topic.exists():
            topic.parent.mkdir(parents=True, exist_ok=True)
            _write_changed(topic, f"# {topic.parent.name.replace('_', ' ').title()}\n")
        if (topic.name == "index.md" and topic.parent.parent == OUTPUT.parent
                and f"{topic.parent.name}/index" not in root_text):
            root_entries.append(topic)
        lines = [START, "", "## Python modules", "", "```{toctree}", ":maxdepth: 1", ""]
        for page in sorted(pages):
            link = Path(os.path.relpath(page, topic.parent)).with_suffix("").as_posix()
            label = "Python module" if page.stem == topic.stem else titles[page]
            lines.append(f"{label} <{link}>")
        lines.extend(["```", "", END])
        _update_navigation(topic, "\n".join(lines))
    for path in OUTPUT.parent.rglob("*.md"):
        if OUTPUT not in path.parents and path not in topics and START in path.read_text(encoding="utf-8"):
            _update_navigation(path, "")
    lines = []
    if root_entries:
        lines = [ROOT_START, "", ".. toctree::", "   :hidden:", ""]
        for page in sorted(root_entries):
            lines.append("   " + Path(os.path.relpath(page, root_index.parent)).with_suffix("").as_posix())
        lines.extend(["", ROOT_END])
    _update_navigation(root_index, "\n".join(lines), root=True)


def main() -> None:
    topics: dict[Path, list[Path]] = {}
    sources: dict[Path, Path] = {}
    for source in sorted(SOURCE.rglob("*.py")):
        if source.name == "__init__.py":
            continue
        topic = topic_for(source)
        relative = source.relative_to(SOURCE)
        # This concept guide describes the base class. Keep the existing
        # reference page for the standalone field functions and native tabs.
        if topic.stem == source.stem and relative.as_posix() != "environment/magnetic_field_model/magnetic_field_model.py":
            continue
        page = OUTPUT / relative.with_suffix(".md")
        topics.setdefault(topic, []).append(page)
        sources[page] = source

    counts = Counter(title_for(page) for page in sources)
    titles = {}
    for page, source in sources.items():
        title = title_for(page)
        if counts[title] > 1:
            title = f"{title_for(page.parent)} {title}"
        titles[page] = title
        write_module_page(source, title)
    write_topic_navigation(topics, titles)
    for page in OUTPUT.rglob("*.md"):
        if page not in sources and _is_generated(page):
            page.unlink()
    print(f"Generated {len(sources)} Python module pages under {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
