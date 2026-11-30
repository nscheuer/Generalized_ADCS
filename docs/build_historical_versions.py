"""Build the documentation of every release and add a version switcher.

Usage, from the repository root, after the latest docs are built into SITE::

    python docs/build_historical_versions.py SITE

For every tag ``vX.Y.Z`` that has ``docs/source/conf.py``, this checks the tag
out into a temporary worktree, builds that release's own documentation source
with its own ``conf.py`` into ``SITE/vX.Y.Z/``, and post-processes the pages so
they load the current ``_static/version-switcher.js``. It then writes
``SITE/versions.json``, which the switcher reads. The latest documentation
stays at the root of SITE, so existing URLs keep working.

Pass ``--tags v0.2.1 v0.2.2`` to build only some releases (for a quick local
check). A release that fails to build is reported and left out of the list.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TAG = re.compile(r"v(\d+)\.(\d+)\.(\d+)")

# Inline copy of the switcher rules in custom.css, for archived builds whose
# own custom.css predates them.
STYLE = """<style>
.adcs-version-switcher{display:flex;align-items:center;gap:.5rem;margin:0 var(--sidebar-item-spacing-horizontal,1rem) .75rem;font-size:var(--sidebar-item-font-size,.875rem)}
.adcs-version-switcher label{color:var(--color-foreground-secondary)}
.adcs-version-switcher select{flex:1;padding:.25rem .4rem;color:var(--color-foreground-primary);background:var(--color-background-primary);border:1px solid var(--color-background-border);border-radius:4px;font:inherit}
.adcs-version-banner{margin:0 0 1.25rem;padding:.6rem .9rem;border-left:4px solid var(--color-brand-primary);background:var(--color-admonition-background,var(--color-background-secondary));border-radius:4px}
</style>"""


def run(*args: str | Path, cwd: Path | None = None) -> None:
    subprocess.run([str(a) for a in args], cwd=cwd, check=True)


def release_tags() -> list[str]:
    tags = subprocess.check_output(["git", "tag", "--list", "v*"], cwd=REPO, text=True).split()
    tags = [t for t in tags if TAG.fullmatch(t)]
    return sorted(tags, key=lambda t: tuple(int(x) for x in TAG.fullmatch(t).groups()), reverse=True)


def build_release(tag: str, site: Path) -> bool:
    out = site / tag
    with tempfile.TemporaryDirectory(prefix="adcs-docs-") as temp:
        checkout = Path(temp) / "checkout"
        run("git", "worktree", "add", "--detach", "--quiet", checkout, tag, cwd=REPO)
        try:
            source = checkout / "docs" / "source"
            if not (source / "conf.py").is_file():
                print(f"{tag}: no docs/source/conf.py, skipped")
                return False
            # The API pages are generated, exactly as the release's own CI did.
            run(sys.executable, "-m", "sphinx.ext.apidoc", "-q", "-f", "-e", "--maxdepth", "1",
                "-o", source, checkout / "ADCS")
            if out.exists():
                shutil.rmtree(out)
            # conf.py puts the checkout root first on sys.path, so autodoc
            # documents that release's ADCS package, not the installed one.
            run(sys.executable, "-m", "sphinx", "-q", "-b", "html", "-j", "auto",
                "-d", Path(temp) / "doctrees", source, out, cwd=checkout / "docs")
        except subprocess.CalledProcessError as error:
            print(f"{tag}: build failed ({error}), left out", file=sys.stderr)
            shutil.rmtree(out, ignore_errors=True)
            return False
        finally:
            run("git", "worktree", "remove", "--force", checkout, cwd=REPO)
    return True


def add_switcher(site: Path, tag: str) -> None:
    """Load the root's version-switcher.js from every page of an archived build."""
    for page in (site / tag).rglob("*.html"):
        root = os.path.relpath(site, page.parent).replace(os.sep, "/")
        head = ('<meta name="robots" content="noindex">' + STYLE)
        tail = f'<script src="{root}/_static/version-switcher.js"></script>'
        html = page.read_text(encoding="utf-8")
        if "version-switcher.js" in html:
            continue
        html = html.replace("</head>", head + "</head>", 1).replace("</body>", tail + "</body>", 1)
        page.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("site", type=Path, help="built latest documentation (the site root)")
    parser.add_argument("--tags", nargs="*", help="build only these release tags")
    args = parser.parse_args()
    site = args.site.resolve()
    if not (site / "_static" / "version-switcher.js").is_file():
        sys.exit(f"{site} has no _static/version-switcher.js; build the latest docs there first")

    tags = args.tags if args.tags else release_tags()
    built = []
    for tag in tags:
        print(f"building {tag}")
        if build_release(tag, site):
            add_switcher(site, tag)
            built.append(tag)

    versions = [{"label": "latest", "path": ""}]
    versions += [{"label": t[1:], "path": f"{t}/"} for t in release_tags() if t in built]
    (site / "versions.json").write_text(json.dumps({"versions": versions}, indent=2) + "\n")
    print(f"wrote versions.json: latest + {', '.join(t for t in built) or 'no releases'}")


if __name__ == "__main__":
    main()
