"""Turn ``results/results.json`` into README/docs graphics (light and dark SVG).

Run in the GenADCS 3.0 environment (it has matplotlib)::

    .bench/genadcs3/bin/python benchmarks/make_charts.py [results.json] [out_dir]

Writes, for each theme ``light``/``dark``:

* ``speed-<theme>.svg``    small multiples: steps/s per tool for each scenario,
                           plus final-position error at the comparison duration
* ``scaling-<theme>.svg``  wall-clock time vs simulated duration (log-log)
* ``speedup-<theme>.svg``  speed-up over Generalized ADCS 2.x, with the 3.0
                           backends grouped by a bracket
and ``table.md`` (Markdown) / ``table.rst`` (reST) with every headline number.
"""

from __future__ import annotations

import json
import math
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

HERE = Path(__file__).resolve().parent

ORDER = ["genadcs3-rust", "genadcs3-cpp", "genadcs3-python", "genadcs2", "basilisk", "orekit"]
LABEL = {
    "genadcs3-rust": "Rust",
    "genadcs3-cpp": "C++",
    "genadcs3-python": "Python",
    "genadcs2": "2.x",
    "basilisk": "Basilisk",
    "orekit": "Orekit",
}
LEGEND = {
    "genadcs3-rust": "Generalized ADCS 3.0 · Rust",
    "genadcs3-cpp": "Generalized ADCS 3.0 · C++",
    "genadcs3-python": "Generalized ADCS 3.0 · Python (Numba)",
    "genadcs2": "Generalized ADCS 2.x",
    "basilisk": "Basilisk",
    "orekit": "Orekit",
}
OURS = {"genadcs3-rust", "genadcs3-cpp", "genadcs3-python"}

THEMES = {
    "light": {
        "bg": "#ffffff",
        "fg": "#14202e",
        "soft": "#414e5e",
        "faint": "#5f6b7a",
        "grid": "#e3e8ee",
        "ours": ["#003d7a", "#0a6fd1", "#5aa5ec"],
        "prev": "#6b7683",
        "others": {"basilisk": "#98a2ae", "orekit": "#c2c9d1"},
        "group": "#0a5cad",
    },
    "dark": {
        "bg": "#0f1620",
        "fg": "#e5ecf4",
        "soft": "#b6c2d0",
        "faint": "#93a1b2",
        "grid": "#253244",
        "ours": ["#a9d5ff", "#4d9eff", "#2468b8"],
        "prev": "#8793a1",
        "others": {"basilisk": "#64707e", "orekit": "#465160"},
        "group": "#80c0ff",
    },
}
FONT = ["Inter", "Segoe UI", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans", "sans-serif"]


def color(key, t):
    if key in OURS:
        return t["ours"][["genadcs3-rust", "genadcs3-cpp", "genadcs3-python"].index(key)]
    if key == "genadcs2":
        return t["prev"]
    return t["others"][key]


def setup(t):
    plt.rcParams.update(
        {
            "svg.fonttype": "none",
            "font.family": "sans-serif",
            "font.sans-serif": FONT,
            "font.size": 12,
            "axes.edgecolor": t["grid"],
            "axes.labelcolor": t["soft"],
            "xtick.color": t["soft"],
            "ytick.color": t["faint"],
            "text.color": t["fg"],
            "figure.facecolor": t["bg"],
            "axes.facecolor": t["bg"],
            "savefig.facecolor": t["bg"],
        }
    )


def headline(runs, scenario):
    # Report only completed runs at the same requested duration. A failed
    # long run must not silently turn a short sample into the headline.
    last = max((r["fraction"] for r in runs), default=None)
    return {
        r["key"]: r
        for r in runs
        if r.get("final") and r["scenario"] == scenario and r["fraction"] == last
    }


def fmt_rate(v):
    if v >= 1e6:
        return f"{v / 1e6:.1f}M"
    if v >= 1e3:
        return f"{v / 1e3:.0f}k" if v >= 1e4 else f"{v / 1e3:.1f}k"
    return f"{v:.0f}"


def fmt_tick(v, _pos=None):
    """Plain axis labels (1k, 10k, 1M) instead of powers of ten."""
    for size, suffix in ((1e6, "M"), (1e3, "k")):
        if v >= size:
            return f"{v / size:g}{suffix}"
    return f"{v:g}"


def fmt_times(v, _pos=None):
    return f"{v:,.0f}×" if v >= 10 else f"{v:.2g}×"


def fmt_seconds(v, _pos=None):
    if v >= 1:
        return f"{v:.3g} s"
    return f"{v * 1e3:.3g} ms"


def footer(fig, meta, t, extra):
    """The scenario, the machine, and one chart-specific note."""
    sc = meta["scenario"]
    system = meta["os"].split()[0] + (" (WSL2)" if meta.get("wsl") else "")
    text = [
        (
            f"500 km, {sc['inclination_deg']}° circular orbit, J2 gravity, torque-free 12 kg spacecraft, "
            f"RK4 orbit with dt = {sc['dt_s']} s. 2.x attitude uses RK45. Timed after warm-up."
        ),
        (
            f"{meta['cpu']}, {meta['logical_cpus']} threads, {system}. "
            f"{meta['date_utc'][:10]}, commit {meta.get('git_commit')}."
        ),
        extra,
    ]
    width = int(fig.get_figwidth() * 13)
    lines = [line for part in text for line in textwrap.wrap(part, width)]
    fig.text(
        0.012,
        0.015,
        "\n".join(lines),
        fontsize=9.5,
        color=t["faint"],
        ha="left",
        va="bottom",
        linespacing=1.4,
    )


def bracket(ax, i0, i1, t):
    """Bracket below the x tick labels grouping the Generalized ADCS 3.0 bars."""
    trans = ax.get_xaxis_transform()
    y = -0.13
    ax.plot(
        [i0 - 0.35, i0 - 0.35, i1 + 0.35, i1 + 0.35],
        [y + 0.025, y, y, y + 0.025],
        transform=trans,
        color=t["group"],
        lw=1.4,
        clip_on=False,
    )
    ax.text(
        (i0 + i1) / 2,
        y - 0.02,
        "Generalized ADCS 3.0",
        transform=trans,
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
        color=t["group"],
        clip_on=False,
    )


def bars(ax, keys, vals, t, title, subtitle, fmt, base=0.0, missing="not run"):
    """One panel of solid, directly labeled bars. ``None`` values print ``missing``."""
    xs = np.arange(len(keys))
    for x, k, v in zip(xs, keys, vals):
        if v is None:
            ax.annotate(
                missing,
                (x, base),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
                color=t["faint"],
                style="italic",
                linespacing=1.2,
            )
            continue
        ax.bar(x, v - base, 0.72, bottom=base, color=color(k, t), zorder=2)
        ax.annotate(
            fmt(v),
            (x, max(v, base)),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            zorder=3,
            fontsize=12,
            color=t["fg"] if k in OURS else t["soft"],
            fontweight="bold" if k in OURS else "normal",
        )
    ax.set_xticks(xs, [LABEL[k] for k in keys], fontsize=11)
    for lbl, k in zip(ax.get_xticklabels(), keys):
        if k in OURS:
            lbl.set_fontweight("bold")
            lbl.set_color(t["fg"])
    ours_idx = [i for i, k in enumerate(keys) if k in OURS]
    if ours_idx:
        bracket(ax, ours_idx[0], ours_idx[-1], t)
    ax.set_xlim(-0.6, len(keys) - 0.4)
    ax.tick_params(axis="both", length=0)
    ax.tick_params(axis="y", labelsize=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=t["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=t["fg"], pad=26)
    ax.text(0, 1.035, subtitle, transform=ax.transAxes, fontsize=11, color=t["soft"])


def log_axis(ax, lo, hi, fmt):
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(fmt))


def no_results(ax, text):
    ax.set_axis_off()
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)


def speed_chart(res, t, out):
    runs, meta = res["runs"], res["meta"]
    coupled, orbit = headline(runs, "coupled"), headline(runs, "orbit")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1, 1, 0.85]})

    # Both speed panels share one axis, so bar heights compare across panels.
    rates = [r["steps_per_s"] for data in (coupled, orbit) for r in data.values()]
    panels = ((axes[0], coupled, "Attitude + orbit"), (axes[1], orbit, "Orbit benchmark"))
    for ax, data, title in panels:
        if not data:
            no_results(ax, f"{title}\nNo results")
            continue
        lo = 10 ** math.floor(math.log10(min(rates) / 2))  # keep the slowest bar visible
        log_axis(ax, lo, max(rates) * 3, fmt_tick)
        keys = [k for k in ORDER if k in data or (k == "orekit" and k in orbit)]
        bars(
            ax,
            keys,
            [data[k]["steps_per_s"] if k in data else None for k in keys],
            t,
            title,
            "Steps per second, log scale. Higher is better.",
            fmt_rate,
            base=lo,
            missing="orbit\nonly",
        )

    errors = {k: r["errors"]["position_m"] * 1e6 for k, r in coupled.items() if r.get("errors")}
    if errors:
        axes[2].set_ylim(0, max(errors.values()) * 1.3)
        keys = [k for k in ORDER if k in errors]
        bars(
            axes[2],
            keys,
            [errors[k] for k in keys],
            t,
            "Final position error",
            "Micrometers. All at the float64 rounding limit.",
            lambda v: f"{v:.2f}",
        )
    else:
        no_results(axes[2], "Final position error\nNo results")
    fig.subplots_adjust(left=0.045, right=0.99, top=0.84, bottom=0.285, wspace=0.17)
    footer(
        fig,
        meta,
        t,
        "The orbit benchmark includes attitude for 3.0 and Basilisk. Orekit has no "
        "attitude dynamics. The position errors are not a ranking.",
    )
    fig.savefig(out)
    plt.close(fig)


def spread_labels(ys, gap):
    """Move log-scale label positions apart until neighbors differ by ``gap`` decades."""
    order = sorted(range(len(ys)), key=ys.__getitem__)
    pos = [math.log10(y) for y in ys]
    for _ in range(200):
        moved = False
        for a, b in itertools.pairwise(order):
            short = gap - (pos[b] - pos[a])
            if short > 1e-9:
                pos[a] -= short / 2
                pos[b] += short / 2
                moved = True
        if not moved:
            break
    return [10**v for v in pos]


def scaling_chart(res, t, out):
    runs, meta = res["runs"], res["meta"]
    fracs, period = meta["scenario"]["fractions"], meta["scenario"]["orbit_period_s"]
    fig, ax = plt.subplots(figsize=(14, 6))
    lines = {}
    for k in ORDER:
        pts = sorted(
            (r["fraction"], r["median_s"])
            for r in runs
            if r["key"] == k and r["scenario"] == "coupled" and r.get("final")
        )
        if pts:
            lines[k] = pts
    if not lines:
        no_results(ax, "No attitude + orbit results")
        fig.savefig(out)
        plt.close(fig)
        return
    for k, pts in lines.items():
        ours = k in OURS
        ax.plot(
            [f * period / 60 for f, _ in pts],
            [y for _, y in pts],
            "-o",
            color=color(k, t),
            lw=3 if ours else 2,
            ms=8 if ours else 6,
            markeredgecolor=t["bg"],
            markeredgewidth=1.5,
            zorder=3 if ours else 2,
        )

    every = [y for pts in lines.values() for _, y in pts]
    ax.set_xscale("log")
    log_axis(ax, min(every) / 2, max(every) * 2, fmt_seconds)
    ax.set_xticks(
        [f * period / 60 for f in fracs], [f"{f * period / 60:.0f} min\n{f:g} orbit" for f in fracs]
    )
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(length=0)
    ax.grid(color=t["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title(
        "Run time against simulated time, attitude + orbit",
        loc="left",
        fontsize=15,
        fontweight="bold",
        color=t["fg"],
        pad=26,
    )
    ax.text(
        0,
        1.03,
        "Wall-clock time, log scale. Lower is better.",
        transform=ax.transAxes,
        fontsize=11,
        color=t["soft"],
    )

    # Name each line at its right end instead of in a legend.
    base = dict(lines.get("genadcs2", []))
    span = math.log10(ax.get_ylim()[1] / ax.get_ylim()[0])
    ends = [pts[-1] for pts in lines.values()]
    spots = spread_labels([y for _, y in ends], gap=span * 0.06)
    for k, (frac, y), spot in zip(lines, ends, spots):
        text = f"{LEGEND[k]}: {fmt_seconds(y)}"
        if frac in base and k != "genadcs2":
            text += f" ({fmt_times(base[frac] / y)} as fast as 2.x)"
        ax.annotate(
            text,
            (frac * period / 60, y),
            xytext=(1.02, spot),
            textcoords=ax.get_yaxis_transform(),
            va="center",
            fontsize=11,
            annotation_clip=False,
            fontweight="bold" if k in OURS else "normal",
            color=t["fg"] if k in OURS else t["soft"],
            arrowprops={
                "arrowstyle": "-",
                "color": color(k, t),
                "lw": 1.2,
                "shrinkA": 2,
                "shrinkB": 6,
            },
        )
    fig.subplots_adjust(left=0.065, right=0.60, top=0.86, bottom=0.25)
    footer(fig, meta, t, "Each point is the median run. Labels give the longest duration.")
    fig.savefig(out)
    plt.close(fig)


def speedup_chart(res, t, out):
    runs, meta = res["runs"], res["meta"]
    groups = [("coupled", "Attitude + orbit"), ("orbit", "Orbit benchmark")]
    factors = {}
    for scenario, _ in groups:
        data = headline(runs, scenario)
        if "genadcs2" in data:
            base = data["genadcs2"]["median_s"]
            factors[scenario] = {k: base / data[k]["median_s"] for k in ORDER if k in data}
    every = [v for f in factors.values() for v in f.values()]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    for ax, (scenario, title) in zip(axes, groups):
        if scenario not in factors:
            no_results(ax, f"{title}\nNo 2.x baseline")
            continue
        # Bars start at 1x, so their length is the speed-up itself.
        log_axis(ax, 1.0 if min(every) >= 1 else min(every) / 1.5, max(every) * 3, fmt_times)
        f = factors[scenario]
        bars(
            ax,
            list(f),
            list(f.values()),
            t,
            title,
            "Times as fast as Generalized ADCS 2.x, log scale. Higher is better.",
            fmt_times,
            base=1.0,
        )
        ax.axhline(1.0, color=t["faint"], lw=1.2, zorder=1)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.84, bottom=0.285, wspace=0.12)
    footer(
        fig,
        meta,
        t,
        "1× is Generalized ADCS 2.x. The orbit benchmark includes attitude for 3.0 and Basilisk.",
    )
    fig.savefig(out)
    plt.close(fig)


def round_rate(v):
    """Three significant digits: the runs vary by more than the rest."""
    return f"{round(v, 2 - math.floor(math.log10(v))):,.0f}"


def tables(res, outdir):
    runs, _meta = res["runs"], res["meta"]
    rows = []
    for k in ORDER:
        row = [LEGEND[k]]
        for scenario in ("coupled", "orbit"):
            r = headline(runs, scenario).get(k)
            row.append(round_rate(r["steps_per_s"]) if r else "—")
        r = headline(runs, "coupled").get(k) or headline(runs, "orbit").get(k)
        e = (r or {}).get("errors", {})
        row.append(f"{e['position_m'] * 1e6:.2f}" if "position_m" in e else "—")
        row.append(f"{e['attitude_deg']:.1e}" if "attitude_deg" in e else "—")
        rows.append(row)
    head = [
        "Tool",
        "Attitude + orbit [steps/s]",
        "Orbit benchmark [steps/s]",
        "Final position error (float64 floor) [µm]",
        "Final attitude error [deg]",
    ]
    md = ["| " + " | ".join(head) + " |", "|" + "|".join([":--"] + [":-:"] * 4) + "|"]
    for row in rows:
        cells = [f"**{c}**" if row[0].startswith("Generalized ADCS 3.0") else c for c in row]
        md.append("| " + " | ".join(cells) + " |")
    (outdir / "table.md").write_text("\n".join(md) + "\n")
    rst = [".. list-table::", "   :header-rows: 1", "   :widths: 34 18 18 15 15", ""]
    for i, row in enumerate([head] + rows):
        for j, c in enumerate(row):
            rst.append(
                ("   * - " if j == 0 else "     - ")
                + (f"**{c}**" if i and row[0].startswith("Generalized ADCS 3.0") and j == 0 else c)
            )
    (outdir / "table.rst").write_text("\n".join(rst) + "\n")


def readme_block(res, outdir):
    """Results table for the README, generated from the data (the headline numbers live in the hero image)."""
    return (outdir / "table.md").read_text().rstrip()


def update_readme(res, outdir):
    readme = HERE.parent / "README.md"
    start, end = "<!-- benchmarks:start -->", "<!-- benchmarks:end -->"
    text = readme.read_text()
    if start not in text or end not in text:
        return
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    note = "<!-- Generated by benchmarks/make_charts.py from benchmarks/results/results.json; do not edit by hand. -->"
    readme.write_text(f"{head}{start}\n{note}\n\n{readme_block(res, outdir)}\n\n{end}{tail}")
    print("updated the benchmark block in README.md")


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "results.json"
    outdir = Path(sys.argv[2]) if len(sys.argv) > 2 else src.parent
    outdir.mkdir(parents=True, exist_ok=True)
    res = json.loads(src.read_text())
    for name, t in THEMES.items():
        setup(t)
        speed_chart(res, t, outdir / f"speed-{name}.svg")
        scaling_chart(res, t, outdir / f"scaling-{name}.svg")
        speedup_chart(res, t, outdir / f"speedup-{name}.svg")
    tables(res, outdir)
    print(
        "wrote",
        ", ".join(sorted(p.name for p in outdir.iterdir() if p.suffix in (".svg", ".md", ".rst"))),
    )
    if len(sys.argv) <= 2:  # default location: also publish into the docs and README
        update_readme(res, outdir)
        docs = HERE.parent / "docs" / "source" / "_static" / "benchmarks"
        docs.mkdir(parents=True, exist_ok=True)
        for p in outdir.iterdir():
            if p.suffix == ".svg":
                (docs / p.name).write_bytes(p.read_bytes())
            elif p.suffix == ".rst":  # .inc so Sphinx does not treat it as a page
                (docs / "table.inc").write_bytes(p.read_bytes())
        print("copied charts and table.rst to", docs.relative_to(HERE.parent))


if __name__ == "__main__":
    main()
