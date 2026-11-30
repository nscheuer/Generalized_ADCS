"""Draw the README graphics (light and dark SVG) from real data.

Run from the repository root in the GenADCS 3.0 environment::

    python assets/readme_figures.py

* ``poster-<theme>.svg``       title and a speed chart, read from benchmarks/results/results.json
* ``tile-<name>-<theme>.svg``  the "Start here" buttons; GitHub ignores CSS, so the
                               README links image tiles instead of styled cards

Every number shown is read from the benchmark results.
"""

from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets"
RESULTS = ROOT / "benchmarks" / "results" / "results.json"

THEMES = {
    "light": dict(bg="#fbfcfe", card="#f3f6fb", fg="#14202e", soft="#4f5d6e", faint="#8a96a6",
                  line="#dfe5ee", accent="#0066cc", accent2="#3d8ce0", accent3="#8ab8ec",
                  grey="#b5bcc6", prev="#a9c8ec"),
    "dark": dict(bg="#0f1620", card="#162130", fg="#e5ecf4", soft="#a3b1c2", faint="#6f7e91",
                 line="#253244", accent="#80c0ff", accent2="#4d9eff", accent3="#2f7bd6",
                 grey="#5d6876", prev="#3a5578"),
}
SANS = "ui-sans-serif, -apple-system, 'Segoe UI', Inter, Roboto, Helvetica, Arial, sans-serif"

TOOLS = (("2.x", "genadcs2"), ("3.0 · Python", "genadcs3-python"), ("Basilisk", "basilisk"),
         ("3.0 · C++", "genadcs3-cpp"), ("3.0 · Rust", "genadcs3-rust"))


# --------------------------------------------------------------------------- data
def benchmark_numbers():
    res = json.loads(RESULTS.read_text())
    last = max(r["fraction"] for r in res["runs"] if r.get("final"))
    head = {(r["scenario"], r["key"]): r for r in res["runs"]
            if r.get("final") and r["fraction"] == last}
    old = head[("coupled", "genadcs2")]
    bars = [(label, head[("coupled", key)]["steps_per_s"], key,
             old["median_s"] / head[("coupled", key)]["median_s"])
            for label, key in TOOLS if ("coupled", key) in head]
    bars.sort(key=lambda b: b[1])  # slowest on the left, fastest on the right
    return {"bars": bars, "meta": res["meta"]}


def fmt_rate(v):
    if v >= 1e6:
        return f"{v / 1e6:.2f}M"
    if v >= 1e3:
        return f"{v / 1e3:.1f}k" if v < 1e5 else f"{v / 1e3:.0f}k"
    return f"{v:.0f}"


# --------------------------------------------------------------------------- poster
def poster(t, n):
    W, H = 1280, 560
    # Chart area on the right.
    cx, cy, cw, ch = 610, 92, 610, 330
    vals = [v for _, v, _, _ in n["bars"]]
    lo, hi = 2.0, math.log10(max(vals) * 2.5)
    y_of = lambda v: cy + ch - (math.log10(v) - lo) / (hi - lo) * ch
    grid = []
    for e in range(int(math.ceil(lo)), int(hi) + 1):
        y = y_of(10 ** e)
        lab = {2: "100", 3: "1k", 4: "10k", 5: "100k", 6: "1M", 7: "10M"}.get(e, f"1e{e}")
        grid.append(f'<line x1="{cx}" y1="{y:.1f}" x2="{cx + cw}" y2="{y:.1f}" stroke="{t["line"]}"/>'
                    f'<text x="{cx - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="{SANS}" '
                    f'font-size="13" fill="{t["faint"]}">{lab}</text>')
    slot = cw / len(n["bars"])
    bw = slot * 0.56
    bars = []
    for i, (label, v, key, speedup) in enumerate(n["bars"]):
        x = cx + i * slot + (slot - bw) / 2
        y = y_of(v)
        ours = key.startswith("genadcs3")
        color = (t["accent"] if key == "genadcs3-rust" else t["accent2"] if key == "genadcs3-cpp"
                 else t["accent3"] if key == "genadcs3-python" else t["prev"] if key == "genadcs2" else t["grey"])
        weight = "700" if ours else "500"
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{cy + ch - y:.1f}" rx="5" fill="{color}"/>'
            f'<text x="{x + bw / 2:.1f}" y="{y - 10:.1f}" text-anchor="middle" font-family="{SANS}" '
            f'font-size="17" font-weight="{weight}" fill="{t["fg"]}">{fmt_rate(v)}</text>'
            f'<text x="{x + bw / 2:.1f}" y="{cy + ch + 24}" text-anchor="middle" font-family="{SANS}" '
            f'font-size="15" font-weight="{weight}" fill="{t["fg"] if ours else t["soft"]}">{escape(label)}</text>')
        if ours:
            bars.append(f'<text x="{x + bw / 2:.1f}" y="{cy + ch + 44}" text-anchor="middle" font-family="{SANS}" '
                        f'font-size="13" fill="{t["accent"]}">{speedup:,.0f}× vs 2.x</text>')
    meta, sc = n["meta"], n["meta"]["scenario"] if isinstance(n["meta"].get("scenario"), dict) else {}
    foot = (f"Torque-free 12 kg spacecraft, 500 km 51.6° orbit with J2, fixed-step RK4 at dt = 0.25 s, "
            f"full state recorded every step · {meta['cpu']} · {meta['date_utc'][:10]} · commit {meta.get('git_commit')}")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="Generalized ADCS 3.0, a Python-compatible ADCS mission simulator. Simulation steps per second, attitude plus orbit: {', '.join(f'{escape(l)} {v:,.0f}' for l, v, _, _ in n['bars'])}.">
  <defs><pattern id="dots" width="22" height="22" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1.1" fill="{t['line']}"/></pattern></defs>
  <rect width="{W}" height="{H}" rx="18" fill="{t['bg']}"/>
  <rect width="{W}" height="{H}" rx="18" fill="url(#dots)" opacity="0.6"/>
  <rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="18" fill="none" stroke="{t['line']}"/>
  <text x="60" y="150" font-family="{SANS}" font-size="15" font-weight="700" letter-spacing="2" fill="{t['accent']}">SPACECRAFT ADCS SIMULATION</text>
  <text x="60" y="222" font-family="{SANS}" font-size="64" font-weight="800" letter-spacing="-2" fill="{t['fg']}">Generalized</text>
  <text x="60" y="292" font-family="{SANS}" font-size="64" font-weight="800" letter-spacing="-2" fill="{t['fg']}">ADCS 3.0</text>
  <text x="60" y="348" font-family="{SANS}" font-size="24" fill="{t['soft']}">Python-compatible ADCS</text>
  <text x="60" y="380" font-family="{SANS}" font-size="24" fill="{t['soft']}">mission simulator</text>
  <text x="60" y="428" font-family="{SANS}" font-size="16" font-weight="600" fill="{t['accent']}">Python · C++ · Rust backends</text>
  <text x="{cx}" y="{cy - 40}" font-family="{SANS}" font-size="13" font-weight="700" letter-spacing="1" fill="{t['faint']}">SIMULATION STEPS PER SECOND · ATTITUDE + ORBIT · LOG SCALE</text>
  {''.join(grid)}
  {''.join(bars)}
  <text x="60" y="{H - 26}" font-family="{SANS}" font-size="14" fill="{t['faint']}">{escape(foot)}</text>
</svg>
"""


# --------------------------------------------------------------------------- tiles
ICONS = {
    # 24x24 line icons, drawn at 2x.
    "download": '<path d="M12 3v12m0 0l-5-5m5 5l5-5M4 19h16" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5 9-5zm-9 9l9 5 9-5M3 16l9 5 9-5" fill="none" stroke-width="2" stroke-linejoin="round"/>',
    "cap": '<path d="M2 9l10-5 10 5-10 5L2 9zm4 2v5c0 1.7 2.7 3 6 3s6-1.3 6-3v-5M22 9v6" fill="none" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>',
    "code": '<path d="M8 6l-6 6 6 6M16 6l6 6-6 6" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
}
TILES = (
    ("installation", "download", "Installation", "Set up a checkout and build the backends"),
    ("learning-genadcs", "layers", "Learning GenADCS", "How the package fits together"),
    ("learning-adcs", "cap", "Learning ADCS", "A course in spacecraft ADCS"),
    ("api", "code", "API Reference", "Python, C++ and Rust, side by side"),
)


def tile(t, icon, title, desc):
    W, H = 420, 112
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="{escape(title)}: {escape(desc)}">
  <rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="12" fill="{t['card']}" stroke="{t['line']}" stroke-width="1.5"/>
  <g transform="translate(26 32) scale(2)" stroke="{t['accent']}">{ICONS[icon]}</g>
  <text x="96" y="50" font-family="{SANS}" font-size="22" font-weight="700" fill="{t['fg']}">{escape(title)}</text>
  <text x="96" y="78" font-family="{SANS}" font-size="15" fill="{t['soft']}">{escape(desc)}</text>
</svg>
"""


def main():
    numbers = benchmark_numbers()
    for name, t in THEMES.items():
        (OUT / f"poster-{name}.svg").write_text(poster(t, numbers))
        for key, icon, title, desc in TILES:
            (OUT / f"tile-{key}-{name}.svg").write_text(tile(t, icon, title, desc))
    print("wrote poster and tile SVGs to", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
