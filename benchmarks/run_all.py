#!/usr/bin/env python3
"""Run the Generalized ADCS benchmark suite and write ``results.json``.

Usage (from the repository root, after ``bash benchmarks/setup.sh``)::

    python3 benchmarks/run_all.py            # full suite (~5-15 min)
    python3 benchmarks/run_all.py --quick    # short smoke test

Each tool runs in its own virtual environment under ``.bench/`` (created by
``setup.sh``), so their dependencies never conflict. This script only needs the
Python standard library. Close other heavy programs while it runs; plug in a
laptop and keep it from sleeping.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BENCH = ROOT / ".bench"
sys.path.insert(0, str(HERE))
import scenario as S  # noqa: E402

BIN = "Scripts" if os.name == "nt" else "bin"


def py(env: str) -> Path:
    return BENCH / env / BIN / ("python.exe" if os.name == "nt" else "python")


# (key, environment, runner script, extra args, scenarios)
TOOLS = [
    ("genadcs3-python", "genadcs3", "genadcs3_runner.py", ["--variant", "python"], ("coupled", "orbit")),
    ("genadcs3-cpp", "genadcs3", "genadcs3_runner.py", ["--variant", "cpp"], ("coupled", "orbit")),
    ("genadcs3-rust", "genadcs3", "genadcs3_runner.py", ["--variant", "rust"], ("coupled", "orbit")),
    ("genadcs2", "adcs2", "adcs2_runner.py", [], ("coupled", "orbit")),
    ("basilisk", "basilisk", "basilisk_runner.py", [], ("coupled", "orbit")),
    ("orekit", "orekit", "orekit_runner.py", [], ("orbit",)),
]


def run_json(cmd, timeout):
    proc = subprocess.run(cmd, cwd=HERE / "runners", capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))} failed:\n{proc.stderr[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def cpu_name() -> str:
    try:
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
        if os.name == "nt":
            return platform.processor()
    except Exception:
        pass
    return platform.processor() or "unknown"


def memory_gb():
    try:
        if sys.platform.startswith("linux"):
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1024 ** 2, 1)
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
            return round(int(out) / 1024 ** 3, 1)
    except Exception:
        pass
    return None


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    except Exception:
        return None


def spread_text(samples, steps):
    """Spread of the timed runs in steps/s, for the console: the middle half
    (interquartile range) from 4 runs, the full range from 2 or 3 runs."""
    n = len(samples)
    if n < 2:
        return ""
    if n >= 4:
        q1, _, q3 = statistics.quantiles(samples, n=4)
        return f", middle half {steps / q3:,.0f}-{steps / q1:,.0f}, n={n}"
    return f", range {steps / max(samples):,.0f}-{steps / min(samples):,.0f}, n={n}"


def final_times(run):
    """Epochs [s] of a run's final orbital state and of its final attitude.

    A runner reports ``t`` (and ``t_attitude``) when its final state is not at
    exactly steps * dt; 2.x is a few nanoseconds off the grid in the orbit.
    """
    final = run["final"]
    t = float(final.get("t", run["steps"] * S.DT))
    return t, float(final.get("t_attitude", t))


def errors(final, ref, ref_attitude=None):
    """Errors of a final state; ``ref_attitude`` if attitude has its own epoch."""
    ref_attitude = ref_attitude or ref
    out = {"position_m": math.dist(final["r"], ref["r"]),
           "velocity_m_s": math.dist(final["v"], ref["v"])}
    if final.get("dcm_bi") is not None:
        out["attitude_deg"] = S.dcm_angle_deg(final["dcm_bi"], ref_attitude["dcm_bi"])
        out["rate_rad_s"] = math.dist(final["w"], ref_attitude["w"])
    return out


def _compare_final_state(run, refs):
    """Use the epoch of each state for its errors and integration estimate."""
    t, t_attitude = final_times(run)
    orbit, attitude = refs[repr(t)], refs[repr(t_attitude)]
    run["errors"] = errors(run["final"], orbit, attitude)
    run["reference_time_s"] = t
    estimate = dict(orbit["estimated_error"])
    if run["final"].get("dcm_bi") is not None:
        run["attitude_reference_time_s"] = t_attitude
        for key in ("attitude_deg", "rate_rad_s"):
            estimate[key] = attitude["estimated_error"][key]
    run["reference_estimated_error"] = estimate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="short smoke test, not for publishing")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--only", nargs="+", help="tool keys to run (default: all available)")
    ap.add_argument("--out", default=str(HERE / "results" / "results.json"))
    args = ap.parse_args()

    fractions = (0.01, 0.02) if args.quick else S.DURATION_FRACTIONS
    headline = fractions[-1]
    tools = [t for t in TOOLS if not args.only or t[0] in args.only]
    missing = [t[0] for t in tools if not py(t[1]).exists()]
    if missing:
        print(f"Skipping (environment not set up): {', '.join(missing)}. Run benchmarks/setup.sh.")
    tools = [t for t in tools if t[0] not in missing]

    runs = []
    for scenario in ("coupled", "orbit"):
        for key, env, script, extra, scenarios in tools:
            if scenario not in scenarios:
                continue
            for fraction in fractions:
                steps = S.steps_for(fraction)
                repeats = args.repeats if fraction == headline else 1
                cmd = [str(py(env)), script, "--scenario", scenario, "--steps", str(steps),
                       "--repeats", str(repeats), *extra]
                print(f"[{scenario:7}] {key:16} {fraction:>6.3f} orbit ({steps:>6} steps) ...", end=" ", flush=True)
                try:
                    res = run_json(cmd, timeout=3600)
                except Exception as exc:  # keep going; record the failure
                    print("FAILED")
                    runs.append({"key": key, "scenario": scenario, "fraction": fraction,
                                 "steps": steps, "error": str(exc)})
                    continue
                med = sorted(res["samples_s"])[len(res["samples_s"]) // 2]
                spread = spread_text(res["samples_s"], steps)
                print(f"{med:8.3f} s  ({steps / med:,.0f} steps/s{spread})")
                res.update(key=key, fraction=fraction, median_s=med, steps_per_s=steps / med)
                runs.append(res)

    # Each tool is compared at the epoch its final state really has, not at
    # the nominal steps * dt. repr() keeps every bit of the float on the way.
    finished = [r for r in runs if r.get("final")]
    if not finished:
        for run in runs:
            if "error" in run:
                print(f"{run['key']} ({run['scenario']}): {run['error']}", file=sys.stderr)
        raise SystemExit("No benchmark produced a final state. No results were written.")
    times = sorted({t for r in finished for t in final_times(r)})
    print("Computing extended-precision reference solutions ...", flush=True)
    refs = run_json([sys.executable, "reference_runner.py", *map(repr, times)], timeout=3600)
    for r in finished:
        _compare_final_state(r, refs)
    worst = {name: max(ref["estimated_error"][name] for ref in refs.values())
             for name in ("position_m", "velocity_m_s", "attitude_deg", "rate_rad_s")}
    print("Reference integration estimate (largest correction over all times): "
          f"position {worst['position_m']:.1e} m, attitude {worst['attitude_deg']:.1e} deg")

    meta = {
        "date_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "quick": args.quick,
        "repeats": args.repeats,
        "git_commit": git_commit(),
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "memory_gb": memory_gb(),
        "os": f"{platform.system()} {platform.release()}",
        "wsl": "microsoft" in platform.release().lower(),
        "python": platform.python_version(),
        "scenario": {
            "dt_s": S.DT, "orbit_period_s": S.ORBIT_PERIOD, "altitude_m": S.ALTITUDE,
            "inclination_deg": S.INCLINATION_DEG, "mass_kg": S.MASS, "inertia_kg_m2": S.INERTIA_DIAG,
            "mu": S.MU, "r_earth": S.R_EARTH, "j2": S.J2,
            "r_geometry": S.R_GEOMETRY, "gravity_model": "EGM2008-TT-J2",
            "fractions": list(fractions),
            "descriptions": S.SCENARIOS,
        },
        "reference": {
            "method": (f"classic RK4 in {S.REFERENCE_DIGITS}-digit decimal arithmetic with steps "
                       "dt, dt/2 and dt/4 and two Richardson extrapolations; each tool compared "
                       "at the epoch of its own final state"),
            "estimate_basis": "Final Richardson correction before conversion to float64",
            "estimated_error": worst,
            "rk4_truncation": {name: max(ref["rk4_truncation"][name] for ref in refs.values())
                               for name in ("position_m", "attitude_deg")},
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "runs": runs}, indent=1))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
