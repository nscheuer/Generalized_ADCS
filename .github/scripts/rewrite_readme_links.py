"""Rewrite relative links and image paths in README.md to absolute GitHub URLs for PyPI."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

_EXTERNAL_PREFIXES = ("http://", "https://", "mailto:", "data:", "#", "/")


def _is_relative(target: str) -> bool:
    """Return True if *target* is a repository-relative path."""
    target = target.strip()
    if not target or target.startswith(_EXTERNAL_PREFIXES):
        return False
    return "://" not in target.split("/", 1)[0]


def _normalize(target: str) -> str:
    return target.strip().lstrip("./")


def rewrite_readme(text: str, repo_root: Path, repo: str, ref: str) -> str:
    """Rewrite relative image and file/directory links in *text* to GitHub URLs."""
    raw_base = f"https://raw.githubusercontent.com/{repo}/{ref}"
    gh_base = f"https://github.com/{repo}"

    def _to_raw(target: str) -> str:
        return f"{raw_base}/{_normalize(target)}"

    def _to_github(target: str) -> str:
        clean = _normalize(target)
        fs_part = clean.split("#", 1)[0].split("?", 1)[0]
        kind = "tree" if (repo_root / fs_part).is_dir() else "blob"
        return f"{gh_base}/{kind}/{ref}/{clean}"

    # HTML src="..." and srcset="..."
    def _repl_html_img(m: re.Match[str]) -> str:
        attr, quote, target = m.group(1), m.group(2), m.group(3)
        if not _is_relative(target):
            return m.group(0)
        return f"{attr}={quote}{_to_raw(target)}{quote}"

    text = re.sub(r'\b(src|srcset)=(["\'])([^"\']+)\2', _repl_html_img, text)

    # HTML href="..."
    def _repl_html_href(m: re.Match[str]) -> str:
        quote, target = m.group(1), m.group(2)
        if not _is_relative(target):
            return m.group(0)
        return f"href={quote}{_to_github(target)}{quote}"

    text = re.sub(r'\bhref=(["\'])([^"\']+)\1', _repl_html_href, text)

    # Markdown images ![alt](target) and links [text](target)
    def _repl_md(m: re.Match[str]) -> str:
        bang, label, target = m.group(1), m.group(2), m.group(3)
        if not _is_relative(target):
            return m.group(0)
        url = _to_raw(target) if bang else _to_github(target)
        return f"{bang}[{label}]({url})"

    text = re.sub(r'(!?)\[([^\]]*)\]\(([^)\s]+)\)', _repl_md, text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--repo", default="nscheuer/Generalized_ADCS")
    parser.add_argument("--ref", default="main")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    repo_root = args.readme.resolve().parent
    original = args.readme.read_text(encoding="utf-8")
    rewritten = rewrite_readme(original, repo_root, args.repo, args.ref)
    out_path = args.output or args.readme
    out_path.write_text(rewritten, encoding="utf-8")


if __name__ == "__main__":
    main()
