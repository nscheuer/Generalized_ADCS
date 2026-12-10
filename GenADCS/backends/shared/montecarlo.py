"""Monte Carlo configuration and multithreaded simulation runner across all backends."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.simulationresult import MonteCarloResult, SimulationResult
from GenADCS.backends.shared.simulationresult.resultsformat import ResultsFormat

Sampler = Callable[[np.random.Generator], Any]


def _json_safe(value: Any) -> Any:
    """Convert NumPy scalars/arrays and simple objects into JSON-serializable values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if hasattr(value, "hamilton_components"):
        return np.asarray(value.hamilton_components, dtype=float).tolist()
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return repr(value)


@dataclass(slots=True)
class MonteCarloConfig:
    """Per-run randomization specification for :func:`simulate_mc`.

    Every field accepts a callable ``fn(rng: np.random.Generator) -> value``
    that draws a randomized value for each Monte Carlo run. Short aliases
    ``q`` (``attitude``), ``w`` (``rate``), and ``h`` (``wheel_momentum``)
    are supported for concise setup.
    """

    # Initial attitude & angular rate
    attitude: Sampler | None = None
    q: Sampler | None = None
    rate: Sampler | None = None
    w: Sampler | None = None

    # Reaction wheel initial momenta
    wheel_momentum: Sampler | None = None
    h: Sampler | None = None

    # Orbit & orbital position
    orbit: Sampler | None = None
    keplerian_elements: Sampler | None = None
    position: Sampler | None = None
    velocity: Sampler | None = None
    julian_date: Sampler | None = None

    # Goal attitudes (single callable for initial ADCS mode, or {mode_name: callable})
    goal: Sampler | dict[str, Sampler] | None = None

    # Spacecraft geometry, dynamics, sensors, and estimator initial state
    mass: Sampler | None = None
    inertia: Sampler | None = None
    center_of_mass: Sampler | None = None
    cd: Sampler | None = None
    residual_dipole: Sampler | None = None
    sensor_biases: Sampler | dict[int, Sampler] | None = None
    estimator_quaternion: Sampler | None = None
    estimator_rate: Sampler | None = None
    estimator_covariance: Sampler | None = None

    # Arbitrary escape hatch: (rng, satellite, dynamics, state) -> (satellite, dynamics, state)
    custom: Callable[[np.random.Generator, Any, Any, Any], tuple[Any, Any, Any]] | None = None

    def __post_init__(self) -> None:
        if self.attitude is not None and self.q is not None:
            raise ValueError("specify either 'attitude' or 'q', not both")
        if self.rate is not None and self.w is not None:
            raise ValueError("specify either 'rate' or 'w', not both")
        if self.wheel_momentum is not None and self.h is not None:
            raise ValueError("specify either 'wheel_momentum' or 'h', not both")
        if self.orbit is not None and (
            self.keplerian_elements is not None
            or self.position is not None
            or self.velocity is not None
        ):
            raise ValueError("specify 'orbit' or element/Cartesian overrides, not both")
        if self.keplerian_elements is not None and (
            self.position is not None or self.velocity is not None
        ):
            raise ValueError("specify 'keplerian_elements' or 'position'/'velocity', not both")

    @property
    def _attitude_sampler(self) -> Sampler | None:
        return self.attitude if self.attitude is not None else self.q

    @property
    def _rate_sampler(self) -> Sampler | None:
        return self.rate if self.rate is not None else self.w

    @property
    def _wheel_sampler(self) -> Sampler | None:
        return self.wheel_momentum if self.wheel_momentum is not None else self.h


MCConfig = MonteCarloConfig


def _keplerian_to_cartesian(
    a: float,
    e: float,
    inc: float,
    raan: float,
    argp: float,
    nu: float,
    mu: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert classical Keplerian elements (SI, radians) to ECI position and velocity."""
    p = a * (1.0 - e * e)
    cos_nu, sin_nu = np.cos(nu), np.sin(nu)
    r_mag = p / (1.0 + e * cos_nu)
    r_pf = np.array([r_mag * cos_nu, r_mag * sin_nu, 0.0], dtype=np.float64)
    v_scale = np.sqrt(mu / p)
    v_pf = np.array([-v_scale * sin_nu, v_scale * (e + cos_nu), 0.0], dtype=np.float64)

    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = np.cos(inc), np.sin(inc)
    cw, sw = np.cos(argp), np.sin(argp)
    rot = np.array(
        [
            [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
            [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
            [sw * si, cw * si, ci],
        ],
        dtype=np.float64,
    )
    return rot @ r_pf, rot @ v_pf


def _apply_mc_config(
    rng: np.random.Generator,
    satellite: Any,
    dynamics: Any,
    state: Any,
    config: MonteCarloConfig | None,
    mu: float = 3.986004418e14,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Materialize a single randomized ``(satellite, dynamics, state)`` tuple."""
    recorded: dict[str, Any] = {}
    if config is None:
        return satellite, dynamics, state, recorded

    # --- State: attitude, rate, internal, orbit ---
    attitude = state.attitude
    att_sampler = config._attitude_sampler
    rate_sampler = config._rate_sampler
    if att_sampler is not None or rate_sampler is not None:
        new_q = att_sampler(rng) if att_sampler is not None else attitude.orientation
        new_w = rate_sampler(rng) if rate_sampler is not None else attitude.rates
        if att_sampler is not None:
            recorded["q"] = _json_safe(new_q)
        if rate_sampler is not None:
            recorded["w"] = _json_safe(new_w)
        attitude = type(attitude)(orientation=new_q, rates=new_w)

    internal = state.internal
    wheel_sampler = config._wheel_sampler
    if wheel_sampler is not None:
        new_h = wheel_sampler(rng)
        recorded["h"] = _json_safe(new_h)
        internal = type(internal)(wheel_momentum=new_h)

    orbit = state.orbit
    if config.orbit is not None:
        orbit = config.orbit(rng)
        recorded["orbit_position"] = _json_safe(orbit.position)
        recorded["orbit_velocity"] = _json_safe(orbit.velocity)
        recorded["julian_date"] = float(orbit.julian_date)
    elif config.keplerian_elements is not None:
        elems = tuple(float(x) for x in config.keplerian_elements(rng))
        if len(elems) != 6:
            raise ValueError("keplerian_elements sampler must return 6 elements (a, e, i, raan, argp, nu)")
        jd = float(config.julian_date(rng)) if config.julian_date is not None else float(orbit.julian_date)
        pos, vel = _keplerian_to_cartesian(*elems, mu=mu)
        orbit = type(orbit).from_cartesian(pos, vel, julian_date=jd, ephemeris=orbit.ephemeris)
        recorded["keplerian_elements"] = list(elems)
        if config.julian_date is not None:
            recorded["julian_date"] = jd
    elif config.position is not None or config.velocity is not None or config.julian_date is not None:
        pos = config.position(rng) if config.position is not None else orbit.position
        vel = config.velocity(rng) if config.velocity is not None else orbit.velocity
        jd = float(config.julian_date(rng)) if config.julian_date is not None else float(orbit.julian_date)
        orbit = type(orbit).from_cartesian(pos, vel, julian_date=jd, ephemeris=orbit.ephemeris)
        if config.position is not None:
            recorded["position"] = _json_safe(pos)
        if config.velocity is not None:
            recorded["velocity"] = _json_safe(vel)
        if config.julian_date is not None:
            recorded["julian_date"] = jd

    new_state = replace(state, attitude=attitude, orbit=orbit, internal=internal)

    # --- Satellite: geometry, panels, ADCS goals/sensors/estimator ---
    new_sat = satellite
    geom = satellite.geometry
    geom_updates: dict[str, Any] = {}
    if config.mass is not None:
        m = float(config.mass(rng))
        geom_updates["mass"] = m
        recorded["mass"] = m
    if config.inertia is not None:
        j = np.asarray(config.inertia(rng), dtype=np.float64)
        geom_updates["inertia"] = j
        recorded["inertia"] = _json_safe(j)
    if config.center_of_mass is not None:
        com = tuple(float(x) for x in config.center_of_mass(rng))
        geom_updates["center_of_mass"] = com
        recorded["center_of_mass"] = list(com)
    if config.cd is not None:
        cd_val = float(config.cd(rng))
        geom_updates["panels"] = [replace(p, cd=cd_val) for p in geom.panels]
        recorded["cd"] = cd_val
    if geom_updates:
        geom = replace(geom, **geom_updates)
        new_sat = replace(new_sat, geometry=geom)

    adcs = new_sat.adcs
    adcs_updates: dict[str, Any] = {}
    if config.goal is not None:
        sm = getattr(adcs, "state_machine", None)
        if sm is None:
            raise ValueError("MCConfig.goal requires satellite.adcs.state_machine")
        if callable(config.goal):
            drawn_goal = config.goal(rng)
            new_modes = [
                replace(m, goal=drawn_goal) if m.name == sm.initial else m
                for m in sm.modes
            ]
            recorded["goal"] = _json_safe(drawn_goal)
        elif isinstance(config.goal, dict):
            drawn_goals = {mode_name: fn(rng) for mode_name, fn in config.goal.items()}
            unknown = set(drawn_goals) - {m.name for m in sm.modes}
            if unknown:
                raise ValueError(f"unknown ADCS mode(s) in MCConfig.goal: {sorted(unknown)}")
            new_modes = [
                replace(m, goal=drawn_goals[m.name]) if m.name in drawn_goals else m
                for m in sm.modes
            ]
            recorded["goal"] = {k: _json_safe(v) for k, v in drawn_goals.items()}
        else:
            raise TypeError("MCConfig.goal must be a callable or dict[str, callable]")
        adcs_updates["state_machine"] = replace(sm, modes=new_modes)

    if config.sensor_biases is not None:
        sensors = list(adcs.sensors)
        if callable(config.sensor_biases):
            biases = list(config.sensor_biases(rng))
            if len(biases) != len(sensors):
                raise ValueError(f"expected {len(sensors)} sensor biases, got {len(biases)}")
            new_sensors = []
            for s, b in zip(sensors, biases):
                s_copy = copy.copy(s)
                s_copy.bias = np.asarray(b, dtype=np.float64) if np.ndim(b) else float(b)
                new_sensors.append(s_copy)
            recorded["sensor_biases"] = _json_safe(biases)
        elif isinstance(config.sensor_biases, dict):
            new_sensors = [copy.copy(s) for s in sensors]
            rec_biases = {}
            for idx, fn in config.sensor_biases.items():
                b = fn(rng)
                new_sensors[idx].bias = np.asarray(b, dtype=np.float64) if np.ndim(b) else float(b)
                rec_biases[str(idx)] = _json_safe(b)
            recorded["sensor_biases"] = rec_biases
        else:
            raise TypeError("MCConfig.sensor_biases must be a callable or dict[int, callable]")
        adcs_updates["sensors"] = new_sensors

    if (
        config.estimator_quaternion is not None
        or config.estimator_rate is not None
        or config.estimator_covariance is not None
    ):
        est = adcs.estimator
        if est is None:
            raise ValueError("estimator_* samplers require satellite.adcs.estimator")
        est_copy = copy.copy(est)
        if config.estimator_quaternion is not None:
            eq = config.estimator_quaternion(rng)
            est_copy.quaternion = np.asarray(eq, dtype=np.float64)
            recorded["estimator_quaternion"] = _json_safe(eq)
        if config.estimator_rate is not None:
            ew = config.estimator_rate(rng)
            est_copy.rate = np.asarray(ew, dtype=np.float64)
            recorded["estimator_rate"] = _json_safe(ew)
        if config.estimator_covariance is not None:
            ep = config.estimator_covariance(rng)
            est_copy.covariance = np.asarray(ep, dtype=np.float64)
            recorded["estimator_covariance"] = _json_safe(ep)
        adcs_updates["estimator"] = est_copy

    if adcs_updates:
        new_sat = replace(new_sat, adcs=replace(adcs, **adcs_updates))

    # --- Dynamics: residual dipole ---
    new_dyn = dynamics
    if config.residual_dipole is not None:
        dipole = np.asarray(config.residual_dipole(rng), dtype=np.float64)
        new_torques = []
        found = False
        for t in dynamics.torques:
            if type(t).__name__ == "StaticResidualDipoleModel":
                t_copy = copy.copy(t)
                t_copy.dipole = dipole
                new_torques.append(t_copy)
                found = True
            else:
                new_torques.append(t)
        if not found:
            raise ValueError("MCConfig.residual_dipole requires StaticResidualDipoleModel in dynamics.torques")
        new_dyn = replace(dynamics, torques=new_torques)
        recorded["residual_dipole"] = _json_safe(dipole)

    if config.custom is not None:
        new_sat, new_dyn, new_state = config.custom(rng, new_sat, new_dyn, new_state)

    return new_sat, new_dyn, new_state, recorded


def _run_seed(base_seed: int, run_idx: int) -> int:
    return (base_seed + run_idx * 0x9E3779B97F4A7C15) & 0x7FFF_FFFF_FFFF_FFFF


def simulate_mc(
    satellite: Any,
    environment: Any,
    dynamics: Any,
    state: Any,
    solver: Any,
    mc_config: MonteCarloConfig | Sequence[MonteCarloConfig | None] | None = None,
    *,
    n_runs: int = 100,
    backend: str = "Python",
    resultsformat: ResultsFormat | None = None,
    seed: int | np.integer = 0,
    max_workers: int | None = None,
    progress: bool = False,
) -> MonteCarloResult:
    """Run ``n_runs`` randomized simulations in parallel across any backend.

    Supports both single-satellite (``state`` is a ``State``) and constellation
    (``state`` is a ``Sequence[State]``) Monte Carlo ensembles.
    """
    if isinstance(n_runs, bool) or not isinstance(n_runs, int) or n_runs < 1:
        raise ValueError("n_runs must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    base_seed = int(seed)
    backend = normalize_backend(backend)

    if backend == "Python":
        from GenADCS.backends.python.simulate import simulate as single_sim
        from GenADCS.backends.python.simulate_constellation import simulate_constellation as const_sim
    elif backend == "C":
        from GenADCS.backends.cpp.simulate import simulate as single_sim
        from GenADCS.backends.cpp.simulate_constellation import simulate_constellation as const_sim
    elif backend == "Rust":
        from GenADCS.backends.rust.simulate import simulate as single_sim
        from GenADCS.backends.rust.simulate_constellation import simulate_constellation as const_sim
    else:
        raise ValueError(f"unsupported backend: {backend!r}")

    is_constellation = isinstance(state, Sequence) and not isinstance(state, (str, bytes))
    if is_constellation:
        state_list = list(state)
        if not state_list:
            raise ValueError("state sequence must be nonempty")
        n_sats = len(state_list)
        sat_list = (
            list(satellite)
            if isinstance(satellite, Sequence) and not isinstance(satellite, (str, bytes))
            else [satellite] * n_sats
        )
        dyn_list = (
            list(dynamics)
            if isinstance(dynamics, Sequence) and not isinstance(dynamics, (str, bytes))
            else [dynamics] * n_sats
        )
        if isinstance(mc_config, Sequence):
            cfg_list: list[MonteCarloConfig | None] = list(mc_config)
            if len(cfg_list) != n_sats:
                raise ValueError(f"expected {n_sats} mc_config entries, got {len(cfg_list)}")
        else:
            cfg_list = [mc_config] * n_sats
    else:
        if isinstance(mc_config, Sequence):
            raise TypeError("mc_config sequence is only valid for constellation simulations")

    # Materialize deterministic per-run inputs before launching worker threads.
    mu = float(environment.planetary_body.gravitational_parameter)
    cases: list[tuple[Any, Any, Any, int, dict[str, Any]]] = []
    for r in range(n_runs):
        r_seed = _run_seed(base_seed, r)
        rng = np.random.default_rng(np.random.SeedSequence([base_seed, r]))
        if is_constellation:
            r_sats, r_dyns, r_states = [], [], []
            r_params: dict[str, Any] = {}
            for i, (s, d, st, cfg) in enumerate(zip(sat_list, dyn_list, state_list, cfg_list)):
                ns, nd, nst, rec = _apply_mc_config(rng, s, d, st, cfg, mu=mu)
                r_sats.append(ns)
                r_dyns.append(nd)
                r_states.append(nst)
                if rec:
                    r_params[f"sat_{i:03d}"] = rec
            cases.append((r_sats, r_dyns, r_states, r_seed, r_params))
        else:
            ns, nd, nst, rec = _apply_mc_config(rng, satellite, dynamics, state, mc_config, mu=mu)
            cases.append((ns, nd, nst, r_seed, rec))

    def _exec_run(case: tuple[Any, Any, Any, int, dict[str, Any]]) -> SimulationResult:
        c_sat, c_dyn, c_state, c_seed, _ = case
        if is_constellation:
            return const_sim(
                c_sat, environment, c_dyn, c_state, solver,
                backend=backend, resultsformat=resultsformat, seed=c_seed,
            )
        return single_sim(
            c_sat, environment, c_dyn, c_state, solver,
            backend=backend, resultsformat=resultsformat, seed=c_seed,
        )

    runs: list[SimulationResult | None] = [None] * n_runs
    if max_workers == 1 or n_runs == 1:
        for r, case in enumerate(cases):
            runs[r] = _exec_run(case)
            if progress:
                print(f"\rMonte Carlo ({backend}): {r + 1}/{n_runs}", end="", flush=True)
        if progress:
            print()
    else:
        start_idx = 0
        # Warm up Numba JIT/cache on the first run for Python backend to avoid
        # concurrent cold-cache compilation races across worker threads.
        if backend == "Python":
            runs[0] = _exec_run(cases[0])
            start_idx = 1
            if progress:
                print(f"\rMonte Carlo ({backend}): 1/{n_runs}", end="", flush=True)

        completed = start_idx
        if start_idx < n_runs:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx = {
                    executor.submit(_exec_run, cases[r]): r
                    for r in range(start_idx, n_runs)
                }
                for fut in as_completed(future_to_idx):
                    idx = future_to_idx[fut]
                    runs[idx] = fut.result()
                    completed += 1
                    if progress:
                        print(f"\rMonte Carlo ({backend}): {completed}/{n_runs}", end="", flush=True)
        if progress:
            print()

    final_runs = [r for r in runs if r is not None]
    seeds = [case[3] for case in cases]
    params = [case[4] for case in cases]
    return MonteCarloResult.from_runs(
        final_runs,
        seeds=seeds,
        parameters=params if any(params) else None,
    )
