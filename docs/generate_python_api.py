"""Generate one Sphinx page for every Python backend module."""

from __future__ import annotations

import ast
import os
import shutil
from collections import Counter
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "GenADCS" / "backends" / "python"

BACKENDS = ("python", "cpp", "rust")


def module_name(path: Path) -> str:
    return ".".join(
        ("GenADCS", "backends", "python", *path.relative_to(SOURCE).with_suffix("").parts)
    )


def title_for(path: Path) -> str:
    words = path.stem.replace("_", " ").split()
    acronyms = {
        "adcs",
        "dcm",
        "ekf",
        "gnss",
        "j2",
        "j3",
        "j4",
        "j5",
        "j6",
        "mrp",
        "obc",
        "sgp4",
        "srp",
        "srukf",
        "tle",
        "ukf",
    }
    return " ".join(
        word.upper() if word.lower() in acronyms else word.capitalize() for word in words
    )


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


def wrapper_exports(wrapper: Path, tree: ast.Module) -> set[str]:
    """Find public imports and simple aliases without importing native code."""
    names: set[str] = set()
    public = None
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
                    continue
                # Frame and time wrappers import * from a larger extension.
                # Trust only names the package imports from that same module.
                initializer = wrapper.parent / "__init__.py"
                if initializer.is_file():
                    package = ast.parse(initializer.read_text(encoding="utf-8"))
                    names.update(
                        item.name
                        for entry in package.body
                        if isinstance(entry, ast.ImportFrom)
                        and (entry.level, entry.module) == (node.level, node.module)
                        for item in entry.names
                    )
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if not isinstance(target, ast.Name):
                    continue
                if target.id == "__all__" and isinstance(node.value, (ast.Tuple, ast.List)):
                    public = {
                        item.value
                        for item in node.value.elts
                        if isinstance(item, ast.Constant) and isinstance(item.value, str)
                    }
                elif isinstance(node.value, ast.Name) and node.value.id in names:
                    names.add(target.id)
    if public is not None:
        names.intersection_update(public)
    return {name for name in names if not name.startswith("_")}


def native_wrapper_docs(source: Path, wrapper: Path, module_docs: str) -> str:
    """Keep local definitions and explicitly document matching public re-exports."""
    tree = ast.parse(wrapper.read_text(encoding="utf-8"))
    names = wrapper_exports(wrapper, tree)
    module = ".".join(wrapper.relative_to(ROOT).with_suffix("").parts)
    members = []
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ClassDef) and node.name in names:
            members.append(
                f"\n.. autoclass:: {module}.{node.name}\n   :members:\n   :undoc-members:\n   :no-index:\n"
            )
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            members.append(f"\n.. autofunction:: {module}.{node.name}\n   :no-index:\n")
    if not members and not any(
        isinstance(node, (ast.ClassDef, ast.FunctionDef)) and not node.name.startswith("_")
        for node in tree.body
    ):
        # A compatibility shim with only private helpers has no public API tab.
        return ""
    return module_docs + "".join(members)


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


def write_module_page(source: Path, output: Path, title: str | None = None) -> None:
    target = output / source.relative_to(SOURCE).with_suffix(".md")
    target.parent.mkdir(parents=True, exist_ok=True)
    module = module_name(source)
    title = title or title_for(source)
    text = f"# {title}\n\n`{module}`\n\n"
    text += "The API below is generated from the module and function docstrings, including any equations they contain.\n\n"
    if source == SOURCE / "simulate.py":
        text += (
            "`model_satellite` sets the controller and estimator hardware assumptions. "
            "Use `estimator_models` for individual filters. Without either option, "
            "attitude filters assume zero sensor bias and misalignment. "
            "See {ref}`the model satellite <model-satellite>`.\n\n"
        )
    elif source == SOURCE / "simulate_constellation.py":
        text += (
            "Pass one shared design or one per spacecraft to `model_satellites`. "
            "See {ref}`the model satellite <model-satellite>` for calibration assumptions.\n\n"
        )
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
            if backend != "python":
                reference = native_wrapper_docs(source, counterpart, reference)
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


def remove_navigation(path: Path, start: str, end: str) -> None:
    """Remove only the generated block from a staged copy of a guide."""
    text = path.read_text(encoding="utf-8")
    before, found, rest = text.partition(start)
    if not found:
        return
    _, closed, after = rest.partition(end)
    if not closed:
        raise ValueError(f"Missing navigation end marker {end!r} in {path}")
    path.write_text(before + after.lstrip("\n"), encoding="utf-8")


def write_topic_navigation(titles: dict[Path, str], output: Path) -> None:
    start = "<!-- Python module pages: generated start -->"
    end = "<!-- Python module pages: generated end -->"
    topics: dict[Path, list[Path]] = {}
    for page in titles:
        source = SOURCE / page.relative_to(output).with_suffix(".py")
        topics.setdefault(topic_for(source, output), []).append(page)
    root_index = output.parent / "index.rst"
    root_marker = ".. Auto-discovered API pages"
    root_end = ".. End auto-discovered API pages"
    remove_navigation(root_index, root_marker, root_end)
    for topic in output.parent.rglob("*.md"):
        if output not in topic.parents:
            remove_navigation(topic, start, end)
    root_entries: list[Path] = []
    for topic, pages in topics.items():
        if not topic.exists():
            topic.parent.mkdir(parents=True, exist_ok=True)
            topic.write_text(
                f"# {topic.parent.name.replace('_', ' ').title()}\n\n", encoding="utf-8"
            )
        if (
            topic.name == "index.md"
            and topic.parent.parent == output.parent
            and f"{topic.parent.name}/index" not in root_index.read_text(encoding="utf-8")
        ):
            root_entries.append(topic)
        if topic.suffix == ".rst":
            root_entries.extend(pages)
            continue
        lines = [start, "", "## Python modules", "", "```{toctree}", ":maxdepth: 1", ""]
        for page in sorted(pages):
            link = Path(os.path.relpath(page, topic.parent)).with_suffix("").as_posix()
            label = titles[page]
            lines.append(f"{label} <{link}>")
        lines.extend(["```", "", end, ""])
        with topic.open("a", encoding="utf-8") as out:
            out.write("\n" + "\n".join(lines))
    if root_entries:
        lines = [root_marker, "", ".. toctree::", "   :hidden:", ""]
        lines.extend(
            "   " + Path(os.path.relpath(p, root_index.parent)).with_suffix("").as_posix()
            for p in sorted(root_entries)
        )
        lines.extend(["", root_end])
        text = root_index.read_text(encoding="utf-8").rstrip()
        root_index.write_text(text + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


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
    pages = {
        output / source.relative_to(SOURCE).with_suffix(".md"): source
        for source in modules
        if topic_for(source, output).stem != source.stem
    }
    counts = Counter(title_for(page) for page in pages)
    titles: dict[Path, str] = {}
    for page, source in pages.items():
        title = title_for(page)
        if counts[title] > 1:
            title = f"{title_for(page.parent)} {title}"
        titles[page] = title
        write_module_page(source, output, title)
    write_topic_navigation(titles, output)
    return source_dir


if __name__ == "__main__":
    print(stage_sources(ROOT / "docs" / "_build" / "doctrees"))
