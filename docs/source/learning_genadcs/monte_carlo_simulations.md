# Monte Carlo Simulations

`simulate_mc()` in `GenADCS.backends.shared.montecarlo` executes randomized ensembles of single-satellite or multi-satellite constellation simulations in parallel across the Python, C++, and Rust backends. From a single 64-bit `seed` and one or more `MCConfig` (`MonteCarloConfig`) specifications, it draws reproducible per-trial inputs, distributes trials across `M` CPU workers, isolates any failing trials without aborting the batch, and returns a `MonteCarloResult` ready for statistical plotting, HDF5 archival, and deterministic replay.

```{image} /_static/diagrams/mc_parallel_execution-light.svg
:class: only-light
:alt: simulate_mc materializes all N trial inputs upfront on the main thread, executes them across M workers using ProcessPoolExecutor with Numba warmup on Python or ThreadPoolExecutor on C++ and Rust with inner constellation threading clamped to 1, and collects ordered runs and isolated failures into MonteCarloResult.
```

```{image} /_static/diagrams/mc_parallel_execution-dark.svg
:class: only-dark
:alt: simulate_mc materializes all N trial inputs upfront on the main thread, executes them across M workers using ProcessPoolExecutor with Numba warmup on Python or ThreadPoolExecutor on C++ and Rust with inner constellation threading clamped to 1, and collects ordered runs and isolated failures into MonteCarloResult.
```

## Splitting `N` trials across `M` cores

Calling `simulate_mc(..., n_runs=N, max_workers=M, seed=seed)` separates random-number generation from parallel execution so results never depend on core count or worker completion order:

1. **Upfront deterministic materialization (main thread)**: Before any worker starts, the main thread draws all `N` `(satellite, dynamics, state, solver, noise_seed)` tuples in trial order `r = 0 .. N - 1`. Changing `max_workers` or switching between `"Python"`, `"C"`, and `"Rust"` produces the exact same sequence of drawn parameters and noise seeds.
2. **Backend-matched worker pool (`M` cores)**:
   - **Python backend**: Runs Trial `0` synchronously first to compile and warm up Numba `@njit` kernels, then dispatches Trials `1 .. N - 1` across a `ProcessPoolExecutor` (`fork` context on Linux so workers inherit compiled kernels in memory; on-disk Numba cache on macOS and Windows), bypassing the Python GIL.
   - **C++ & Rust backends**: Compiled integration loops release the GIL, so Trials `0 .. N - 1` execute directly in a `ThreadPoolExecutor` with zero inter-process pickling overhead.
   - **No core oversubscription**: Inside every pool worker, `one_member_thread()` clamps inner constellation parallelism to a single thread per trial because the outer Monte Carlo pool already saturates all `M` cores.
3. **Ordered collection & fault isolation**: As futures complete out of order, successful runs are placed back into their deterministic `run_000 .. run_{N-1}` slots. Any trial that raises during sampling or integration is recorded in `result.failures`—capturing `index`, `run`, `seed`, `error`, `message`, `traceback`, and the `parameters` drawn so far—while the remaining trials finish normally.

:::{admonition} Selecting a backend
:class: tip

Importing `simulate_mc` from `GenADCS` (or `GenADCS.backends.python`) defaults to `backend="Python"`, importing from `GenADCS.backends.cpp` defaults to `"C"`, and importing from `GenADCS.backends.rust` defaults to `"Rust"`. You can override the backend on any call with `simulate_mc(..., backend="Rust")`.
:::

## Randomization, RNG seeds, and per-satellite state machines

Each field on `MCConfig` accepts either a callable `fn(rng: np.random.Generator) -> value` (sampled once per trial) or a fixed value reused across every trial. Arrays returned by samplers are copied immediately so buffers can be safely mutated across calls.

```{image} /_static/diagrams/mc_randomization-light.svg
:class: only-light
:alt: Dual deterministic RNG streams derived from one 64-bit seed: SeedSequence drives ordered MCConfig draws for state, geometry, avionics, dynamics rebuild, custom hook, and timing, split into physical plant and onboard flight-software model, while a golden-ratio 64-bit stride allocates S non-overlapping sensor-noise slots per trial.
```

```{image} /_static/diagrams/mc_randomization-dark.svg
:class: only-dark
:alt: Dual deterministic RNG streams derived from one 64-bit seed: SeedSequence drives ordered MCConfig draws for state, geometry, avionics, dynamics rebuild, custom hook, and timing, split into physical plant and onboard flight-software model, while a golden-ratio 64-bit stride allocates S non-overlapping sensor-noise slots per trial.
```

### `MCConfig` randomization fields

`_apply_mc_config()` evaluates active samplers in a fixed, deterministic sequence for each trial (and in satellite order `0 .. S - 1` for constellations):

| Stage | `MCConfig` fields | Behavior & automatic updates |
|---|---|---|
| **1. Initial state** | `q` (`attitude`), `w` (`rate`), `h` (`wheel_momentum`), `orbit`, `keplerian_elements`, `position`, `velocity`, `julian_date` | Replaces initial `AttitudeState`, `WheelMomentumState`, and `OrbitalState` (choose one of full `orbit`, 6-tuple `keplerian_elements`, or Cartesian `position`/`velocity`, with optional `julian_date` on element/Cartesian overrides). |
| **2. Spacecraft geometry** | `mass`, `inertia`, `center_of_mass`, `cd` | Updates `SatelliteGeometry` (and every panel's drag coefficient when `cd` is drawn). Automatically rebuilds any dynamics models that captured geometry at construction (`StaticGravityGradientModel`, `ZonalForceModel`, `LunisolarForceModel`, drag, and SRP models). |
| **3. Avionics & state machines** | `goal`, `sensor_biases`, `estimator_quaternion`, `estimator_rate`, `estimator_covariance` | `goal` accepts one sampler for the initial ADCS mode or `{mode_name: sampler}` across `ADCSStateMachine` modes. `sensor_biases` accepts a list or `{sensor_idx: sampler}` (numeric offset or full `Bias` model) and rebinds ADCS mode masks, OBC bindings, and telecommands to the replaced sensor objects. Estimator draws update the prior and follow shared filter references across modes. |
| **4. Residual dipole & custom hook** | `residual_dipole`, `custom` | `residual_dipole` updates `StaticResidualDipoleModel` in `dynamics.torques`. `custom(rng, sat, dyn, state) -> (sat, dyn, state)` receives isolated copies for arbitrary correlated or multi-parameter perturbations. |
| **5. Solver timing** | `dt`, `tf` | Rebuilds propagator step size `dt` (preserving adaptive tolerances) and solver duration `tf` per trial. In a constellation, all members share one time grid; the first `MCConfig` specifying `dt` or `tf` supplies it for the run. |

### Physical plant vs. flight-software model

By default, hardware draws (`mass`, `inertia`, `center_of_mass`, `cd`, `sensor_biases`, `residual_dipole`) perturb the **physical plant**, while onboard controllers and estimators keep the **nominal design** spacecraft passed to `simulate_mc()`. To change what flight software knows:

- Omit `model_satellite` / `model_satellites` *(default)*: models uncalibrated manufacturing and alignment uncertainty against nominal onboard tables.
- Pass `model_satellite=calibrated_sat`: supplies a fixed post-calibration hardware model to controllers and estimators across all trials.
- Pass `model_satellite="as_built"`: gives flight software each trial's exact realized plant hardware.
- For constellations, pass `model_satellites` as one broadcast choice or a per-member list such as `model_satellites=[None, "as_built"]`. Individual filters can also be pinned via `estimator_models`.

### Dual 64-bit RNG streams

A single unsigned 64-bit `seed` drives two orthogonal streams for trial `r` (`0 .. N - 1`) in an `S`-satellite study:

- **Parameter stream**: `_parameter_rng(seed, r)` initializes `np.random.SeedSequence([seed & 0xFFFFFFFF, r & 0xFFFFFFFF, seed >> 32, r >> 32])`, placing the low and high 32-bit words in fixed positions so distinct `(seed, r)` pairs never alias.
- **Sensor & runtime noise stream**: `_noise_seed(seed, r * S + i)` advances by the odd 64-bit golden-ratio constant:
  $$\text{seed}_{r, i} = \bigl(\text{seed} + (r \cdot S + i) \times \text{0x9E3779B97F4A7C15}\bigr) \bmod 2^{64}$$
  Trial `r` reserves `S` consecutive slots `r * S .. r * S + S - 1`, ensuring sensor noise never collides across runs or across constellation members.

### Per-satellite state machines in a constellation ensemble

When `state` is a sequence `[state_0, state_1, ...]`, `simulate_mc()` runs a constellation Monte Carlo study. Passing per-member lists `satellites=[sat_0, sat_1, ...]`, `dynamics=[dyn_0, dyn_1, ...]`, and `mc_config=[cfg_0, cfg_1, ...]` lets every spacecraft execute its own independent `OBCStateMachine` and `ADCSStateMachine` under its own uncertainty distribution—for example, a reaction-wheel nadir imager transitioning on `RateBelow(...)` alongside a magnetorquer-assisted spacecraft stepping through `checkout -> detumble -> sun_point` on timed `After(...)` triggers.

## Result formats: single-satellite vs. constellation Monte Carlo

### Single-satellite `MonteCarloResult`

For a single spacecraft (`S = 1`), `MonteCarloResult` maps each run key (`"run_000"`, `"run_001"`, ...) to a `SimulationResult` holding `satellites["sat_000"]`, alongside top-level `seeds`, flat `parameters[run_key]`, and `failures`:

```{image} /_static/diagrams/mc_result_format-light.svg
:class: only-light
:alt: Single-satellite MonteCarloResult container showing seeds, flat parameters per run_r, failures, and runs['run_000' .. 'run_{N-1}'] each holding satellites['sat_000'] as a SatelliteResult.
```

```{image} /_static/diagrams/mc_result_format-dark.svg
:class: only-dark
:alt: Single-satellite MonteCarloResult container showing seeds, flat parameters per run_r, failures, and runs['run_000' .. 'run_{N-1}'] each holding satellites['sat_000'] as a SatelliteResult.
```

Saving an ensemble with `mc.save("ensemble.h5")` writes HDF5 **schema version 6** (`kind = "monte_carlo"`), with one group per trial and HDF5 hard links deduplicating shared environment, dynamics, solver, and `ResultsFormat` trees across trials. Reloading with `MonteCarloResult.load("ensemble.h5")` restores `runs`, `seeds`, `parameters`, and `failures`, and `mc.rerun()` replays every trial from its saved inputs without re-invoking any sampler functions whenever `mc.rerunnable` is `True`.

### Constellation `MonteCarloResult` (`N` runs × `S` satellites)

For a constellation of `S` satellites across `N` trials, each `mc.runs["run_r"]` is a multi-satellite `SimulationResult` containing `satellites["sat_000"]` through `satellites["sat_{S-1}"]`, and `mc.parameters["run_r"]` nests drawn parameters by satellite key:

```{image} /_static/diagrams/mc_constellation_result_format-light.svg
:class: only-light
:alt: Constellation MonteCarloResult container for N trials by S satellites, showing nested parameters['run_r']['sat_i'], slot r*S noise seeds, and three slicing paths: single trial and satellite, mc.satellite('sat_001') across all N runs, and plot() with satellite='sat_001'.
```

```{image} /_static/diagrams/mc_constellation_result_format-dark.svg
:class: only-dark
:alt: Constellation MonteCarloResult container for N trials by S satellites, showing nested parameters['run_r']['sat_i'], slot r*S noise seeds, and three slicing paths: single trial and satellite, mc.satellite('sat_001') across all N runs, and plot() with satellite='sat_001'.
```

You can slice a constellation `MonteCarloResult` along either axis:

- **One trial, all satellites**: `mc["run_000"]` (or `mc[0]`) returns that trial's `SimulationResult`.
- **One trial, one satellite**: `mc["run_000"].satellites["sat_001"]` returns a single `SatelliteResult`, and `mc.parameters["run_000"]["sat_001"]` inspects its drawn parameters.
- **All `N` trials for one satellite**: `mc.satellite("sat_001")` returns `list[SatelliteResult]` of length `N` for cross-trial statistics.

## Plotting Monte Carlo ensembles

Because iterating over a `MonteCarloResult` yields its `SimulationResult` trials in order, `plot()` in `GenADCS.backends.shared.plotting` accepts `mc` directly. Every `Subplot` class takes `satellite="sat_000"` (or `"sat_001"`, ...) so a single figure can compare different constellation members side by side.

The complete runnable example in `GenADCS/examples/learning_genadcs/monte_carlo.py` simulates a 24-run, 2-satellite constellation ensemble (`sat_000`: reaction-wheel coarse-to-fine nadir pointer; `sat_001`: checkout -> B-dot detumble -> Sun pointer) with independent state machines and `MCConfig` draws:

```{literalinclude} ../../../GenADCS/examples/learning_genadcs/monte_carlo.py
:language: python
:start-at: "# Independent per-satellite randomization configurations"
:end-before: "if args.save is None and not args.show:"
```

### 1. Indexing a single trial and constellation satellite

Index one trial with `mc["run_000"]` (default `mode="single"`) and select `satellite="sat_001"` on each `Subplot` to inspect an individual trajectory alongside its discrete `OBCModePlot` transition timeline:

```{literalinclude} ../../../GenADCS/examples/learning_genadcs/monte_carlo.py
:language: python
:start-at: "# 2. Indexing into a single trial"
:end-before: "# 3. Ensemble modes across all 24 runs"
```

```{image} /_static/learning_genadcs/mc_indexing.png
:alt: Left panel shows sat_001 angular rate magnitude in run_000 holding steady during checkout, damping under B-dot detumble, peaking during the slew at 120 s, and settling to zero. Right panel shows the sat_001 OBC mode timeline stepping from checkout to detumble after 25 s and to sun_point after 95 s.
```

### 2. Spaghetti plot across all trials (`mode="spaghetti"`)

Pass the full `MonteCarloResult` with `mode="spaghetti"` to overlay every trial's trajectory with automatic transparency scaling ($\alpha = \max(0.15, 1/\sqrt{N})$), highlighting transient dispersion, slew peaks, and outlier runs across both satellites:

```{literalinclude} ../../../GenADCS/examples/learning_genadcs/monte_carlo.py
:language: python
:start-at: "# 3. Ensemble modes across all 24 runs"
:end-before: "if __name__ =="
```

```{image} /_static/learning_genadcs/mc_spaghetti.png
:alt: Two-panel spaghetti overlay across all 24 trials. Left: sat_000 body angular rate components x, y, z converging from randomized initial rates and inertias. Right: sat_001 angular rate magnitude trajectories across checkout, detumbling, Sun-slew peak, and convergence.
```

### 3. Statistical envelopes (`mode="1sigma"` and `mode="10-90"`)

When all trials share an identical `times_s` grid (fixed `dt`, `tf`, and `ResultsFormat.N`), statistical modes summarize the ensemble at every recorded timestamp:

- **`mode="1sigma"`** plots the sample mean $\mu(t)$ as a solid curve and shades the $\mu(t) \pm \sigma(t)$ envelope:

```{image} /_static/learning_genadcs/mc_1sigma.png
:alt: Two-panel mean and plus-or-minus one-sigma shaded envelope across 24 trials for sat_000 body angular rates (left) and sat_001 angular rate magnitude (right).
```

- **`mode="10-90"`** plots the sample median (50th percentile) and shades the interdecile 10th–90th percentile band—ideal for skewed non-Gaussian quantities such as rate magnitudes or pointing-error norms that remain strictly non-negative:

```{image} /_static/learning_genadcs/mc_10_90.png
:alt: Two-panel median and 10th-to-90th percentile shaded band across 24 trials for sat_000 body angular rates (left) and sat_001 angular rate magnitude (right).
```
