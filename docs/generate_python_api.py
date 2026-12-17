"""Generate one Sphinx page for every Python backend module."""

from __future__ import annotations

import ast
import os
import shutil
from functools import cache
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "GenADCS" / "backends" / "python"

BACKENDS = ("python", "cpp", "rust")


def module_name(path: Path) -> str:
    return ".".join(("GenADCS", "backends", "python", *path.relative_to(SOURCE).with_suffix("").parts))


def title_for(path: Path) -> str:
    words = path.stem.replace("_", " ").split()
    return " ".join(word.upper() if word.lower() in {"gnss", "ekf", "ukf", "srukf", "mrp", "dcm", "j2", "j3", "j4", "j5", "j6"}
                    else word.capitalize() for word in words)


@cache
def package_exports(initializer: Path) -> frozenset[str]:
    """Read explicit package imports without loading compiled extensions."""
    if not initializer.is_file():
        return frozenset()
    return frozenset(
        alias.asname or alias.name
        for node in ast.parse(initializer.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if not (alias.asname or alias.name).startswith("_")
    )


def native_class_docs(source: Path, counterpart: Path) -> str:
    """Some bindings export classes directly from the corresponding package."""
    exports = package_exports(counterpart.parent / "__init__.py")
    if not exports:
        return ""
    package = ".".join(counterpart.parent.relative_to(ROOT).parts)
    classes = [
        node.name
        for node in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef) and node.name in exports
    ]
    return "\n".join(
        f".. autoclass:: {package}.{name}\n   :members:\n   :undoc-members:\n   :no-index:\n"
        for name in classes
    )


def write_module_page(source: Path, output: Path) -> None:
    target = output / source.relative_to(SOURCE).with_suffix(".md")
    target.parent.mkdir(parents=True, exist_ok=True)
    module = module_name(source)
    title = title_for(source)
    text = f"# {title}\n\n`{module}`\n\n"
    text += "The API below is generated from the module and function docstrings, including any equations they contain.\n\n"
    text += "## API\n\n::::{tab-set}\n\n"
    relative = source.relative_to(SOURCE)
    for backend in BACKENDS:
        counterpart = ROOT / "GenADCS" / "backends" / backend / relative
        if counterpart.is_file():
            backend_module = module.replace(".python.", f".{backend}.", 1)
            reference = (
                f".. automodule:: {backend_module}\n"
                "   :members:\n"
                "   :undoc-members: false\n"
                "   :show-inheritance:\n"
                "   :no-index:\n"
            )
        else:
            reference = native_class_docs(source, counterpart)
            if not reference:
                continue
        label = "C++" if backend == "cpp" else backend.capitalize()
        text += (
            f":::{{tab-item}} {label}\n:sync: {backend}\n\n"
            f"```{{eval-rst}}\n{reference}```\n\n:::\n\n"
        )
    text += "::::\n"
    target.write_text(text, encoding="utf-8")


def topic_for(source: Path, output: Path) -> Path:
    parts = source.relative_to(SOURCE).parts
    if len(parts) == 1:
        return output.parent / "index.rst"
    category = output.parent / parts[0]
    candidates = (
        [p for p in category.rglob("*.md") if output not in p.parents] if category.exists() else []
    )
    names = [*parts[:-1], source.stem]
    matches = [p for p in candidates if p.stem != "index" and p.stem in names]
    if matches:
        return max(matches, key=lambda p: (names.index(p.stem), len(p.parts)))
    return category / "index.md"


def write_topic_navigation(modules: list[Path], output: Path) -> None:
    start = "<!-- Python module pages: generated start -->"
    end = "<!-- Python module pages: generated end -->"
    topics: dict[Path, list[Path]] = {}
    for source in modules:
        topic = topic_for(source, output)
        if topic.stem == source.stem:
            continue
        topics.setdefault(topic, []).append(output / source.relative_to(SOURCE).with_suffix(".md"))
    root_index = output.parent / "index.rst"
    root_text = root_index.read_text()
    root_marker = ".. Auto-discovered API pages"
    if root_marker in root_text:
        root_index.write_text(root_text[:root_text.index(root_marker)].rstrip() + "\n")
    for topic in output.parent.rglob("*.md"):
        if output in topic.parents:
            continue
        text = topic.read_text()
        if start in text:
            text = text[:text.index(start)].rstrip() + "\n"
            topic.write_text(text)
    root_entries: list[Path] = []
    for topic, pages in topics.items():
        if not topic.exists():
            topic.parent.mkdir(parents=True, exist_ok=True)
            topic.write_text(f"# {topic.parent.name.replace('_', ' ').title()}\n\n")
        if (
            topic.name == "index.md"
            and topic.parent.parent == output.parent
            and f"{topic.parent.name}/index" not in root_index.read_text()
        ):
            root_entries.append(topic)
        if topic.suffix == ".rst":
            root_entries.extend(pages)
            continue
        lines = [start, "", "## Python modules", "", "```{toctree}", ":maxdepth: 1", ""]
        for page in sorted(pages):
            link = Path(os.path.relpath(page, topic.parent)).with_suffix("").as_posix()
            label = "Python module" if page.stem == topic.stem else title_for(page)
            lines.append(f"{label} <{link}>")
        lines.extend(["```", "", end, ""])
        with topic.open("a") as out:
            out.write("\n" + "\n".join(lines))
    if root_entries:
        lines = [root_marker, "", ".. toctree::", "   :hidden:", ""]
        lines.extend("   " + Path(os.path.relpath(p, root_index.parent)).with_suffix("").as_posix() for p in sorted(root_entries))
        root_index.write_text(root_index.read_text().rstrip() + "\n\n" + "\n".join(lines) + "\n")


def _link_or_copy(source: Path, target: Path) -> None:
    """Share read-only inputs where possible, with a fallback for Windows."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.symlink_to(source, target_is_directory=True)
    except OSError:
        shutil.copytree(source, target)


def stage_sources(doctreedir: Path) -> Path:
    """Build the module pages and navigation in Sphinx's cache, never in the checkout."""
    original = ROOT / "docs" / "source"
    staged = doctreedir / "genadcs-docs"
    if staged.resolve().is_relative_to(original.resolve()):
        raise ValueError("choose a Sphinx build directory outside docs/source")
    if staged.exists():
        shutil.rmtree(staged)
    source_dir = staged / "docs" / "source"
    # Only the guides need writable copies. Keep relative lesson includes working.
    shutil.copytree(
        original,
        source_dir,
        ignore=shutil.ignore_patterns("_static", "python_reference", "__pycache__"),
    )
    _link_or_copy(original / "_static", source_dir / "_static")
    _link_or_copy(ROOT / "GenADCS" / "examples", staged / "GenADCS" / "examples")
    output = source_dir / "backends" / "python_reference"
    package_exports.cache_clear()
    modules = sorted(path for path in SOURCE.rglob("*.py") if path.name != "__init__.py")
    for source in modules:
        if topic_for(source, output).stem != source.stem:
            write_module_page(source, output)
    write_topic_navigation(modules, output)
    return source_dir


if __name__ == "__main__":
    print(stage_sources(ROOT / "docs" / "_build" / "doctrees"))
