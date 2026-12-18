"""Render the PlantUML diagrams in this folder to light and dark SVGs.

Each ``<name>.puml`` here becomes two files the docs embed:

    docs/source/_static/diagrams/<name>-light.svg
    docs/source/_static/diagrams/<name>-dark.svg

The theme comes from ``_theme-light.iuml`` or ``_theme-dark.iuml``, which this
script includes right after ``@startuml``. Diagram sources therefore hold no
colors of their own.

PlantUML is a pinned jar cached outside the repo, so every machine produces
the same SVGs. Java is required; Graphviz is not, because the theme selects
PlantUML's built-in Smetana layout engine.

Usage::

    python docs/diagrams/render.py              # render every diagram
    python docs/diagrams/render.py states loop  # render only these
    python docs/diagrams/render.py --check      # fail if any SVG is stale
    python docs/diagrams/render.py --download   # fetch the pinned jar first
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

PLANTUML_VERSION = "1.2024.8"
PLANTUML_SHA256 = "b88519d2f37c089a470ee7044ec011a72d130e70a61f7fcaa424179f1c1f4641"
PLANTUML_URL = (
    "https://github.com/plantuml/plantuml/releases/download/"
    f"v{PLANTUML_VERSION}/plantuml-{PLANTUML_VERSION}.jar"
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT_DIR = REPO / "docs" / "source" / "_static" / "diagrams"
VARIANTS = ("light", "dark")

# Extra sources outside this folder that are rendered the same way.
# Maps an output name to its source file.
EXTRA_SOURCES = {
    "simulation_configuration": REPO / "GenADCS" / "backends" / "python" / "simulation_configuration.puml",
}


def default_jar() -> Path:
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return Path(os.environ.get("PLANTUML_JAR", cache / "plantuml" / f"plantuml-{PLANTUML_VERSION}.jar"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_jar(jar: Path, download: bool) -> None:
    if not jar.exists():
        if not download:
            sys.exit(
                f"PlantUML {PLANTUML_VERSION} not found at {jar}.\n"
                f"Run again with --download, or fetch it yourself:\n"
                f"  mkdir -p {jar.parent} && curl -fsSL -o {jar} {PLANTUML_URL}"
            )
        jar.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading PlantUML {PLANTUML_VERSION} to {jar}")
        urllib.request.urlretrieve(PLANTUML_URL, jar)
    actual = sha256(jar)
    if actual != PLANTUML_SHA256:
        sys.exit(f"{jar} has SHA-256 {actual}, expected {PLANTUML_SHA256}. Delete it and download again.")


def sources() -> dict[str, Path]:
    found = {p.stem: p for p in sorted(HERE.glob("*.puml"))}
    found.update(EXTRA_SOURCES)
    return found


def themed(source: Path, variant: str) -> str:
    """Return the diagram text with the theme include inserted after @startuml."""
    theme = (HERE / f"_theme-{variant}.iuml").read_text(encoding="utf-8")
    lines = source.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if line.strip().startswith("@startuml"):
            return "\n".join(lines[: index + 1] + [theme] + lines[index + 1 :]) + "\n"
    sys.exit(f"{source} has no @startuml line")


def render(jar: Path, text: str) -> bytes:
    result = subprocess.run(
        ["java", "-Djava.awt.headless=true", "-jar", str(jar), "-tsvg", "-pipe", "-charset", "UTF-8", "-nometadata"],
        input=text.encode("utf-8"),
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or b"Syntax Error" in result.stdout[:4000]:
        sys.stderr.write(result.stderr.decode("utf-8", "replace"))
        raise RuntimeError("PlantUML failed")
    return result.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="diagram names to render (default: all)")
    parser.add_argument("--check", action="store_true", help="exit 1 if any committed SVG differs")
    parser.add_argument("--download", action="store_true", help="download the pinned jar if missing")
    parser.add_argument("--jar", type=Path, default=default_jar(), help="path to the PlantUML jar")
    args = parser.parse_args()

    if shutil.which("java") is None:
        sys.exit("Java is not installed. On Ubuntu: sudo apt install default-jre-headless")
    ensure_jar(args.jar, args.download)

    available = sources()
    unknown = sorted(set(args.names) - set(available))
    if unknown:
        sys.exit(f"Unknown diagram(s): {', '.join(unknown)}. Known: {', '.join(available)}")
    selected = {name: available[name] for name in (args.names or available)}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stale = []
    for name, source in selected.items():
        for variant in VARIANTS:
            target = OUT_DIR / f"{name}-{variant}.svg"
            svg = render(args.jar, themed(source, variant))
            if args.check:
                if not target.exists() or target.read_bytes() != svg:
                    stale.append(target.relative_to(REPO))
            else:
                target.write_bytes(svg)
                print(f"wrote {target.relative_to(REPO)}")

    if stale:
        print("Out of date; run python docs/diagrams/render.py and commit:")
        for path in stale:
            print(f"  {path}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
