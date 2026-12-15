# Review of `3_0/playground` — changes since Thursday 11 Dec (night)

Scope: `1502d0249..c209ad6dc` (193 commits, ~1,370 files, +153k/−8.5k lines), reviewed
2026-12-15. Three independent sweeps (backend parity, code structure, performance) plus a
full local rebuild of every backend.

## 1. Build & test status (all green)

| Suite | Command | Result |
|---|---|---|
| C++ | `just --justfile build.cpp.just all` | **119/119 ctest pass**, warning-free (warnings are errors) |
| Rust | `just --justfile build.rust.just all` | **547/547 cargo test pass**; 26 warnings before cleanup, **0 after** |
| Python | `just --justfile build.python.just test` | **11,851 pass, 63 skipped** (2×2.5 min, `-n auto`) |
| Differential | `pytest GenADCS/tests/differential` | pass (Python-as-reference parity across backends) |

Benchmarks (i9-13900K, WSL2): Rust 2.18M, C++ 1.45M, Python 168k steps/s — every tool
(Basilisk, Orekit included) re-measured ~2–3× faster than the archived table, so the
committed numbers were simply stale; the working-tree regeneration is committed on
`v100_benchmarks`.

## 2. Do the backends align? — Yes, with a short residual list

Every concept (force/torque models, estimators incl. UKF/SRUKF/MEKF/QUEST/REQUEST/TRIAD,
sensors, actuators, propagators incl. SGP4/SDP4, OBC/FDIR, disturbances, state, noise,
bias, config, HDF5) exists in all three backends with matching names, parameter names and
defaults. Physical constants are pinned to one published value each and enforced by
`tests/conformance/environment/test_physical_constants.py` across all three backends.
Parity is enforced by ~500 differential tests (Python as reference) plus the 8,620-case
conformance suite parameterized over `("python", "cpp", "rust")`.

Genuine gaps (fixed on `v100_alignment`):

1. **`Satellite` constructor** — Python ordered `(geometry, adcs, obc, state_machine)`
   while C++/Rust ordered `(geometry, adcs, state_machine, obc)`, and Rust defaulted
   `state_machine` to `None` where Python/C++ default to a minimal `StateMachine()`
   instance. Python now matches the C++/Rust order (all callers use keywords) and Rust
   defaults to the same minimal instance.
2. **Stale C++ `mu`** — `process_model.hpp` still defaulted `mu = 3.986004418e14` (the
   TCG value); the canonical EGM2008/IERS TT value is `3.986004415e14`. Dead default
   (callers always pass the runtime mu), but it was the one literal left over from the
   "one model, EGM2008" cleanup.

Documented/intentional differences (no action):

- `CustomController`/`CustomEstimator` are Python-only (Numba callbacks); C++/Rust reject
  them at setup, identically. `docs/source/backends/limitations.md` covers this.
- C++ has no standalone noise-subclass wrappers (it consumes the Python classes);
  documented per class in `docs/source/backends/noise/`.
- `AdaptiveRK45AttitudePropagator` is a Python-only placeholder (`step()` raises);
  the shared codec refuses it for C/Rust with a clear message.
- `shared/` standardizes on the Python backend's math as the reference implementation
  (result recording, plotting, viewer) regardless of simulation backend — consistent by
  construction, but "shared" is not backend-neutral.
- `shared/earth_constants.py` reaches only the Python backend; C++/Rust carry identical
  literals, test-pinned.
- Cosmetic signature nits left as-is: Rust `OBCSubsystem(N=None)` (internally `None → 1`,
  same as C++/Python `N=1`); Rust sequential-UKF kwargs not keyword-only; `record_every`
  sentinel `None` (Python) vs `0` (C++/Rust), same "record every step" semantics;
  `StarCatalogue.bright_star_path` static method (C++/Rust) vs module function (Python);
  `helpers.math` flat namespace is wider in C++/Rust (79 names) than Python (40).

## 3. Code structure — solid architecture, localized debt

No conflict markers, no duplicated top-level definitions, **zero TODO/FIXME/XXX/HACK
added in the entire range**. The three backends follow one repeatable recipe (native
module + `_py` bindings + kind-constant dispatch + conformance/differential tests);
tracing SMAD and QUEST/REQUEST end-to-end confirms adding a model takes ~4 files per
backend plus a few dispatch lines. Public-API docstring coverage on the Python backend is
~68% and the non-trivial surface is well documented.

Debts (fixed or noted):

- **HIGH — Python estimator runtime** (`hardware/ADCS_subsystem/estimator/runtime.py`):
  `update_estimator`/`update_augmented_estimator` dispatch on raw ints despite named
  `EST_*` constants in the same file; the two augmented branches are identical but for
  the called step function; the diagnostics guard (`flags & 1020`) and the
  `q/w/covariance` write-back are copy-pasted 5+ times; `_entry_ukf_params` and
  `prepare_ukf_params` are two isinstance ladders that have already diverged
  (defaults `[1, 2, 0, 0, 0]` vs `[1, 2, 0]`; REQUEST row width 5 vs `4 + MEMORY`).
  → refactor tracked on `v100_estimator_runtime`.
- **MEDIUM — duplicated setup logic**: the bus-inertia loop was re-inlined in four
  places despite `model_bus_inertia()` existing; the `wheel_torque_limits` comprehension
  appeared five times; the `init_kind/init_q/init_p` block (merge-artifact fix) was
  copy-pasted into three entry points. → fixed on `v100_model_bus_inertia`
  (`bus_inertia_excluding_rotors`, `max_torque_limits`, `inherited_estimator_init`).
- **MEDIUM — Rust math helpers**: `helpers/math/common.rs` provides `qmul`/`qnorm`/
  `cross3` etc., yet 11 files redefine a local `normalize` and 10 redefine `mul3v`,
  with diverged semantics (`sensor.rs` returns `Result` on zero norm; `kernels.rs`
  divides by zero silently). → consolidation tracked on `v100_rust_math_helpers`.
- **MEDIUM — magic integers**: sensor kind codes and diagnostic flag bits are unnamed
  across all Python kernels (ruff: 32× repeated equality chains; 208× `PLR0913`
  too-many-arguments on ~40-arg numba kernels). Estimator kinds got constants; sensors
  did not. A shared `SENSOR_*`/`DIAG_*` module importable by numba would remove a class
  of off-by-one bugs — recommended next.
- **MEDIUM — monolithic functions**: `prepare_obc*` (Rust 919 / Python 656 lines),
  `simulate_constellation` (597), `sample_sensors` (586), the `integrate` methods
  (~480). Each mixes name resolution, mask compilation, timer collection and validation;
  clean split candidates when touched next.
- **LOW — dead code**: unused locals/imports in five Python files, the discarded `goal_y`
  in the RK4 t=0 block, the duplicated QUEST/REQUEST weights validation, `_tle.py`
  redefining `EARTH_MU` instead of importing the shared constant → fixed on
  `v100_python_dead_code`.
- **LOW — naming/branding**: package dir `NRMLSISE00/` (transposed) with a public
  `NRMLSISE` alias; test dirs mix `estimator/` (sources) and `estimators/` (tests);
  C++/Rust READMEs still say "ADCS Omni"; 83 `#pragma once` vs 99 include guards;
  stale `simulation_configuration.puml` draft; stale `Generalized_ADCS.egg-info/`
  (local-only, deleted).

## 4. Performance — no regressions

- The committed benchmark table was **never re-measured inside the range** — it was
  stale, not regressed. The working-tree rerun shows every tool (including Basilisk and
  Orekit, untouched code) ~2–3× faster: a machine change, not a code change. Backend
  ordering (Rust > C++ > Python) is unchanged.
- Accuracy shift (position error 2.08e-07 → 2.12e-07 m) is explained by the new
  40-digit RK4+Richardson reference (the old float64 reference was itself 1.4e-7 m off)
  and the EGM2008 TT-compatible GM/radius alignment — all tools moved together.
  Attitude error is flat (+0.6%, noise level). Healthy.
- Hot-path scan of the diff found no new per-step allocations, `Box<dyn>` dispatch,
  string formatting, or bounds-check hot spots. The one new per-step finite-state check
  is a **net win in Rust** (replaced four per-stage scans with one per step) and ≤ a few
  % in C++/Python. DOP853 "hold" clamping only activates with noisy disturbances.
- Rust workspace shipped with the **stock release profile** (no LTO, 16 codegen units).
  Thin LTO + `codegen-units = 1` measures **+1.7% average** (up to +6.9%, six of eight
  scenario points faster) → `v100_rust_release_profile`. Fat LTO measured slightly worse.
- Python setup-time dedup (bus inertia etc.) shows no per-step cost; the Python backend
  benchmark re-verified after the machine went quiet.

## 5. Fix branches — PRs #599–#607 (stacked, merge in this order)

Each PR's base is the previous branch; merge top to bottom.

| # | Branch (PR) | Content | Verification |
|---|---|---|---|
| 1 | `v100_benchmarks` (#599) | Regenerated benchmark artifacts (new machine) | charts regenerate cleanly |
| 2 | `v100_review_docs` (#600) | This document | — |
| 3 | `v100_rust_cleanup` (#601) | `#[cfg(test)]`-gate 3 Rust test modules; `fit_tle` wrapper test-only | 547 tests, **0 warnings** (was 26) |
| 4 | `v100_rust_release_profile` (#602) | Thin LTO + codegen-units=1 | +1.7% avg Rust steps/s (measured) |
| 5 | `v100_alignment` (#603) | Satellite order/default, stale C++ mu | C++ 119, Rust 547, Python 11,851 |
| 6 | `v100_python_dead_code` (#604) | Unused locals/imports, shared EARTH_MU, `_validated_weights` | 11,851 tests, ruff F401/F841 clean |
| 7 | `v100_model_bus_inertia` (#605) | `bus_inertia_excluding_rotors`, `max_torque_limits`, `inherited_estimator_init` | 11,851 tests, Python benchmark flat |
| 8 | `v100_estimator_runtime` (#606) | `EST_*`/`DIAGNOSTICS_MASK` constants, merged augmented branches, shared njit scaffolding, unified `_ukf_param_row` (net −46 lines) | 11,851 tests, JIT smoke, benchmark flat vs HEAD |
| 9 | `v100_rust_math_helpers` (#607) | Consolidate `normalize`/`mul`/`mul3v` onto `common.rs` with per-site zero-norm semantics (+38/−194) | 547 Rust tests, 9,699 conformance+differential |

Stack tip re-verified end to end: C++ 119/119, Rust 547/547 (0 warnings), Python
11,851 passed / 63 skipped, differential 1,107/1,107.

## 6. Recommended follow-ups (not blocking)

1. Name the sensor-kind and diagnostic-flag constants shared by all three backends'
   kernels (removes the ruff equality chains and a class of off-by-one bugs).
2. Bundle the ~40-argument numba kernel state into NamedTuples (208× `PLR0913`).
3. Split `prepare_obc*` (Rust/Python) and `simulate_constellation` when next touched.
4. Reach `shared/earth_constants.py` into C++/Rust (or generate their literals from it).
5. Align the `helpers.math` flat namespace (Python exports 40 vs C++/Rust 79).
6. Decide the `NRMLSISE00` directory spelling and deprecate the `NRMLSISE` alias;
   unify `estimator(s)` test-dir naming; refresh "ADCS Omni" branding in READMEs.
7. Consider `#[allow(dead_code)]` hygiene in `coupled_propagators/lib.rs` — the
   `#[path]`+`#[allow(dead_code)]` pattern hides genuinely unused code across crates.
