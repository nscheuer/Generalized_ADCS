"""Write a shields.io-style coverage badge from a coverage.py XML report.

Usage::

    python .github/scripts/coverage_badge.py coverage.xml badges/coverage.svg

The badge is a static SVG, so it needs no outside service. The coverage
workflow publishes it to the ``badges`` branch, and the README shows it from
there.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

# Thresholds (percent) and colours, matching shields.io's palette.
COLOURS = ((90, "#4c1"), (80, "#97ca00"), (70, "#a4a61d"), (60, "#dfb317"), (50, "#fe7d37"), (0, "#e05d44"))


def text_width(text: str) -> int:
    """Approximate width in pixels of 11 px Verdana, as shields.io uses."""
    narrow = set("ijlt.,:;|!'I1 ")
    return int(sum(4 if c in narrow else 7 for c in text)) + 10


def badge(label: str, value: str, colour: str) -> str:
    lw, vw = text_width(label), text_width(value)
    w = lw + vw
    # "flat-square" style, matching the README's other badges.
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="20" role="img" aria-label="{escape(label)}: {escape(value)}">
  <rect width="{lw}" height="20" fill="#555"/>
  <rect x="{lw}" width="{vw}" height="20" fill="{colour}"/>
  <g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" font-size="11">
    <text x="{lw / 2:.1f}" y="14">{escape(label)}</text>
    <text x="{lw + vw / 2:.1f}" y="14">{escape(value)}</text>
  </g>
</svg>
"""


def main() -> None:
    report, out = Path(sys.argv[1]), Path(sys.argv[2])
    percent = float(ET.parse(report).getroot().get("line-rate", 0.0)) * 100
    colour = next(c for threshold, c in COLOURS if percent >= threshold)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(badge("coverage (excl. JIT)", f"{percent:.0f}%", colour))
    print(f"coverage {percent:.1f}% -> {out}")


if __name__ == "__main__":
    main()
