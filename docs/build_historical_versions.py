"""Build the documentation of every release and add a version switcher.

Usage, from the repository root, after the latest docs are built into SITE::

    python docs/build_historical_versions.py SITE

For every tag ``vX.Y.Z`` that has ``docs/source/conf.py``, this checks the tag
out into a temporary worktree, builds that release's own documentation source
with its own ``conf.py`` into ``SITE/vX.Y.Z/``, and post-processes the pages so
they load the current ``_static/version-switcher.js``, are kept out of search
indexes, and carry a canonical link that exists (see ``add_switcher``). Media
that Sphinx copied into both ``_static`` and ``_images`` is kept once (see
``dedupe_media``). It then
writes ``SITE/versions.json``, which the switcher reads. The latest
documentation stays at the root of SITE, so existing URLs keep working.

A page that an archived release has at the root (for example
``release_notes/index.html``, which the 0.2.2 PyPI Changelog link points at, or
``tutorials/index.html``) but the latest documentation no longer builds gets a
small redirect page at the root that opens the newest archived copy (see
``add_root_redirects``). GitHub Pages has no server-side redirects, so these
are HTML pages with a meta refresh.

Pass ``--tags v0.2.1 v0.2.2`` to build only some releases (for a quick local
check). A release that fails to build is reported and left out of the list.
"""

from __future__ import annotations

import argparse
import filecmp
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import quote, unquote

REPO = Path(__file__).resolve().parents[1]
TAG = re.compile(r"v(\d+)\.(\d+)\.(\d+)")


def site_baseurl() -> str:
    """The deployed site root, read from the latest conf.py's html_baseurl."""
    conf = (REPO / "docs" / "source" / "conf.py").read_text(encoding="utf-8")
    match = re.search(r"""^html_baseurl\s*=\s*['"]([^'"]+)['"]""", conf, re.MULTILINE)
    base = match.group(1) if match else "https://nscheuer.github.io/Generalized_ADCS/"
    return base if base.endswith("/") else base + "/"


BASEURL = site_baseurl()
CANONICAL = re.compile(r'<link rel="canonical" href="[^"]*"\s*/?>')
SWITCHER_SRC = re.compile(r'src="[^"]*_static/version-switcher\.js[^"]*"')
REDIRECT_MARK = "<!-- archived-page redirect -->"


def in_latest(site: Path, rel: str) -> bool:
    """Whether the latest build has the page (a redirect from an earlier run does not count)."""
    page = site / rel
    return page.is_file() and REDIRECT_MARK not in page.read_text(encoding="utf-8", errors="ignore")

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
            # 0.2.x releases need apidoc on their ADCS package. Later releases
            # have no ADCS directory: their conf.py generates the pages itself.
            if (checkout / "ADCS").is_dir():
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


IMAGE_REF = re.compile(r"""((?:\.\./)*)_images/([^"'()\s?#,<>]+)(?=["'?#])""")


def dedupe_media(site: Path, tag: str) -> int:
    """Keep one copy of media an archived build has in both ``_static`` and ``_images``.

    Sphinx copies the whole ``_static`` folder and also copies every file an
    ``image`` or ``figure`` directive names into ``_images``, so media under
    ``_static`` that pages show this way is published twice. Each ``_images``
    file that is byte-for-byte equal to a ``_static`` file is removed, and the
    pages that showed it are pointed at the ``_static`` copy. A file that
    anything else still refers to is kept. Returns the number of bytes removed.
    """
    root = site / tag
    images, static = root / "_images", root / "_static"
    if not images.is_dir() or not static.is_dir():
        return 0
    by_size: dict[int, list[Path]] = {}
    for file in static.rglob("*"):
        if file.is_file():
            by_size.setdefault(file.stat().st_size, []).append(file)
    twins: dict[str, str] = {}
    for image in images.iterdir():
        if not image.is_file():
            continue
        for candidate in by_size.get(image.stat().st_size, ()):
            if filecmp.cmp(image, candidate, shallow=False):
                twins[image.name] = quote(candidate.relative_to(root).as_posix())
                break
    if not twins:
        return 0

    def repoint(match: re.Match[str]) -> str:
        twin = twins.get(unquote(match.group(2)))
        return match.group(1) + twin if twin else match.group(0)

    still_used: set[str] = set()
    for file in root.rglob("*"):
        if file.suffix not in (".html", ".js", ".css", ".json") or not file.is_file():
            continue
        text = file.read_text(encoding="utf-8", errors="ignore")
        if "_images/" not in text:
            continue
        if file.suffix == ".html":
            changed = IMAGE_REF.sub(repoint, text)
            if changed != text:
                file.write_text(changed, encoding="utf-8")
            text = changed
        # Raw HTML and other assets can use literal commas or parentheses.
        # Check the remaining paths directly, even when IMAGE_REF skipped them.
        if "_images/" in text:
            decoded = unquote(text)
            still_used.update(name for name in twins if f"_images/{name}" in decoded)
    saved = 0
    for name in twins:
        if name not in still_used:
            saved += (images / name).stat().st_size
            (images / name).unlink()
    return saved


def add_switcher(site: Path, tag: str) -> None:
    """Post-process every page of an archived build.

    Each page loads the root's version-switcher.js (a 0.3.0 or later archive
    ships its own copy, whose versions.json lookup would miss, so its script
    tag is repointed), gets ``noindex``, and gets a canonical link that
    exists. The archived conf.py set html_baseurl to the site root, so its
    pages claimed root URLs such as /tutorials/index.html that the latest
    build no longer has. The canonical link now points at the same page in the
    latest documentation when that page exists, and at the archived page
    itself otherwise.
    """
    for page in (site / tag).rglob("*.html"):
        rel = page.relative_to(site / tag).as_posix()
        root = os.path.relpath(site, page.parent).replace(os.sep, "/")
        switcher = f"{root}/_static/version-switcher.js"
        canonical_url = BASEURL + (rel if in_latest(site, rel) else f"{tag}/{rel}")
        canonical = f'<link rel="canonical" href="{canonical_url}" />'
        html = page.read_text(encoding="utf-8")
        original = html
        if CANONICAL.search(html):
            html = CANONICAL.sub(canonical, html, count=1)
        else:
            html = html.replace("</head>", canonical + "</head>", 1)
        if 'name="robots"' not in html:
            html = html.replace("</head>", '<meta name="robots" content="noindex">' + STYLE + "</head>", 1)
        if "version-switcher.js" in html:
            html = SWITCHER_SRC.sub(f'src="{switcher}"', html)
        else:
            html = html.replace("</body>", f'<script src="{switcher}"></script></body>', 1)
        if html != original:
            page.write_text(html, encoding="utf-8")
    # The archived sitemap lists root URLs for noindex pages; only the latest
    # build's sitemap should be published.
    (site / tag / "sitemap.xml").unlink(missing_ok=True)


REDIRECT = """<!DOCTYPE html>
<!-- archived-page redirect -->
<html lang="en">
<head>
<meta charset="utf-8">
<title>Moved to the {label} documentation</title>
<meta name="robots" content="noindex">
<link rel="canonical" href="{canonical}" />
<meta http-equiv="refresh" content="0; url={target}">
<script>window.location.replace("{target}" + window.location.hash);</script>
</head>
<body>
<p>This page is not part of the latest documentation. It is in the
<a href="{target}">documentation for release {label}</a>.</p>
</body>
</html>
"""


def add_root_redirects(site: Path, tags: list[str]) -> list[str]:
    """Write a root redirect page for every archived page the latest build lacks.

    ``tags`` must be newest first, so each redirect opens the newest release
    that has the page. Returns the root-relative paths written.
    """
    written: list[str] = []
    seen: set[str] = set()
    for tag in tags:
        for page in sorted((site / tag).rglob("*.html")):
            rel = page.relative_to(site / tag).as_posix()
            stub = site / rel
            if rel in seen or in_latest(site, rel):
                continue
            seen.add(rel)
            stub.parent.mkdir(parents=True, exist_ok=True)
            target = os.path.relpath(page, stub.parent).replace(os.sep, "/")
            stub.write_text(REDIRECT.format(label=tag[1:], target=target,
                                            canonical=f"{BASEURL}{tag}/{rel}"), encoding="utf-8")
            written.append(rel)
    return written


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
            saved = dedupe_media(site, tag)
            if saved:
                print(f"{tag}: removed {saved / 1e6:.1f} MB of media duplicated in _images")
            add_switcher(site, tag)
            built.append(tag)

    ordered = [t for t in release_tags() if t in built]
    redirects = add_root_redirects(site, ordered)
    print(f"wrote {len(redirects)} root redirects to archived pages")

    versions = [{"label": "latest", "path": ""}]
    versions += [{"label": t[1:], "path": f"{t}/"} for t in ordered]
    (site / "versions.json").write_text(json.dumps({"versions": versions}, indent=2) + "\n")
    print(f"wrote versions.json: latest + {', '.join(t for t in built) or 'no releases'}")


if __name__ == "__main__":
    main()
