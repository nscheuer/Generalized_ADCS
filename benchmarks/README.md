# Benchmarks

Speed and accuracy of Generalized ADCS 3.0 (Python, C++ and Rust backends)
against Generalized ADCS 2.x, [Basilisk](https://github.com/AVSLab/basilisk)
and [Orekit](https://www.orekit.org/), on one shared scenario.

## Run it

To set up a subset, pass the same keys as `run_all.py --only`. For example, use
`bash benchmarks/setup.sh genadcs3-python basilisk` followed by
`python3 benchmarks/run_all.py --only genadcs3-python basilisk`.
The other keys are `genadcs3-cpp`, `genadcs3-rust`, `genadcs2` and `orekit`.
The three 3.0 variants share a Python environment. Select only the native
builds you need. With no arguments, setup prepares all six tools.

```bash
bash benchmarks/setup.sh            # once: per-tool environments + 3.0 native builds
python3 benchmarks/run_all.py       # ~5-15 min, writes benchmarks/results/results.json
.bench/genadcs3/bin/python benchmarks/make_charts.py   # SVG charts + tables
```

`python3 benchmarks/run_all.py --quick` is a short smoke test (not for
publishing). Run on a quiet, plugged-in machine; the hardware, OS, tool
versions, date and git commit are stored in `results.json`. Read each tool's
`version` from its run record. The charts show the host, date and commit.

If no tool produces a final state, the command exits with an explanation
and leaves the previous results intact. Run the regression checks with
`python -m unittest discover -s benchmarks -p test_reference.py`.

Basilisk 2.12.2 does not support Python 3.15, which GenADCS 3.0 requires. For
the recorded results, `.bench/genadcs3` used Python 3.15 and the other three
environments used Python 3.12. `setup.sh` keeps an environment that already
exists, so create `.bench/basilisk` with an older Python before running it.

If the C++ build cannot find Python after you change Python versions, rename
`build/genadcs_cpp_ninja` and build again. Its cached settings still point to
the old version.

## Scenario

| | |
|---|---|
| Spacecraft | 12 kg rigid body, inertia diag(0.13, 0.10, 0.05) kg m², no torques, no wheels |
| Initial attitude | identity, body rates (0.01, −0.015, 0.02) rad/s |
| Orbit | 500 km circular (r = 6,878,137 m), inclined 51.6° |
| Gravity | central + J2 about the inertial z axis; EGM2008 TT-compatible μ = 3.986004415e14 m³/s², R = 6,378,136.3 m, J2 ≈ 1.082626173852222e-3 |
| Integrator | Fixed-step RK4 at 0.25 s for orbit. GenADCS 2.x uses adaptive RK45 for attitude. |
| Output | full state recorded at every step, by each tool's own mechanism |
| Durations | 1/8, 1/4, 1/2 and 1 orbit (one orbit = 22,708 steps) |

The initial altitude uses 6,378,137 m for the WGS 84 semi-major axis.
The J2 term uses the EGM2008 reference radius. Each new result records
both radii and the gravity model. The GenADCS runner checks GM and the
product J2 × R² before timing. Archived results with μ = 3.986004418e14
used the earlier reference field. Rerun all tools together for a new table.

Two scenarios:

* **Attitude + orbit**: torque-free rotation and the J2 orbit, integrated by every tool that supports both.
* **Orbit only**: J2 orbit propagation.

## Method

* **Speed**: wall-clock time of the propagation call (including each tool's per-step recording), after building the simulation and a warm-up run, both untimed. The headline uses one full orbit and the median of at least 3 runs; fast tools repeat until 2 s of samples are collected (max 20 runs). Reported as simulation steps per second.
* **First use** can take longer. After a fresh install, compiling the Python backend took 15 minutes on a busy 8-core laptop. Later starts load the cached code in seconds. The untimed warm-up excludes initial Numba compilation from the reported Python step rate.
* **Accuracy** uses 40-digit decimal RK4 at three step sizes and two Richardson extrapolations. The reference matches the final orbital epoch (`reference_time_s`) and, when present, the attitude epoch (`attitude_reference_time_s`). The two can differ by nanoseconds in 2.x. Attitude error is the angle between the final inertial-to-body rotation matrices.
* **Precision** is reported as the last extrapolation correction before float64 rounding. This estimates integration convergence. The earlier published tables and charts used SciPy DOP853 at a relative tolerance of 1e-13 and the nominal grid time. Regenerate them together with the results before comparing absolute errors across versions.
* **Isolation**: each tool runs in its own virtual environment (`.bench/<tool>`), launched by `run_all.py` as a subprocess.

## Per-tool notes

| Tool | Version | How it runs the scenario |
|---|---|---|
| Generalized ADCS 3.0 | this branch | `CoupledRK4Propagator` (attitude and orbit together) on the Python (Numba), C++ (pybind11, `-O3`, LTO) or Rust (PyO3, `--release`) backend. The orbit-only scenario runs the same coupled propagator, because 3.0 has no orbit-only numerical J2 propagator. |
| Generalized ADCS 2.x | 0.2.2 (PyPI) | Orbit with its fixed-step RK4 `Orbit` class; attitude with SciPy RK45 (rtol = atol = 1e-7) inside each step, since 2.x has no fixed-step attitude integrator. Earth constants set on the initial `Orbital_State`. Orbit only times the `Orbit` construction, which also evaluates 2.x's environment for every stored state. |
| Basilisk | 2.12.2 (`bsk`) | `Spacecraft` with its default RK4 integrator, J2 through degree-2 spherical harmonics loaded from a coefficient file written from the shared constants; state recorder every step. Basilisk always integrates attitude with the orbit, so orbit only runs the same model. |
| Orekit | 13.1.9 (`orekit-jpype`) | `NumericalPropagator` with `ClassicalRungeKuttaIntegrator` on Cartesian coordinates and `J2OnlyPerturbation`. The ephemeris generator records every step. 10,000-step JVM warm-up before timing. The Orekit runner propagates the orbit only. |

## Files

| Path | What |
|---|---|
| `scenario.py` | the shared scenario, constants and reference solution |
| `runners/*_runner.py` | one script per tool, run inside that tool's environment |
| `run_all.py` | orchestrator: runs everything, computes errors, writes `results/results.json` |
| `make_charts.py` | `results.json` → light/dark SVG charts and `table.md` / `table.rst` |
| `setup.sh` | creates `.bench/` environments and builds the 3.0 backends |
