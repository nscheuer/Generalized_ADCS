"""Monte Carlo configuration and parallel simulation runner across all backends."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import copy
from dataclasses import dataclass, is_dataclass, replace
import inspect
import traceback
from typing import Any

import numpy as np

from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.constellation import one_member_thread
from GenADCS.backends.shared.earth_constants import EARTH_MU_M3_S2
from GenADCS.backends.shared.estimator_overrides import override_arguments, prepare_overrides
from GenADCS.backends.shared.montecarlo_model import (
    custom_inputs,
    ensemble_models,
    model_arguments,
)
from GenADCS.backends.shared.onboard_inputs import FleetInputs, OnboardInputs, member_inputs
from GenADCS.backends.shared.simulationresult import MonteCarloResult, SimulationResult
from GenADCS.backends.shared.simulationresult.resultsformat import ResultsFormat

Sampler = Callable[[np.random.Generator], Any]


def _takes_one_argument(value: object) -> bool:
    """Check whether a sampler accepts a single positional RNG, including defaults."""
    try:
        signature = inspect.signature(value)
    except (TypeError, ValueError):
        # Keep support for callables without an introspectable signature.
        return True
    try:
        signature.bind(None)
    except TypeError:
        return False
    return True


def _sample(value: Any, rng: np.random.Generator) -> Any:
    """Call a sampler once per run, leaving fixed values such as goals alone."""
    if callable(value) and _takes_one_argument(value):
        value = value(rng)
    # All trials and fleet members are drawn before any worker runs. A
    # sampler may legally fill and return the same buffer on every call.
    return value.copy() if isinstance(value, np.ndarray) else value


def _sample_goal(value: Any, rng: np.random.Generator) -> tuple[Any, Any]:
    """Keep the original goal's text in the log while isolating the trial's data."""
    from GenADCS.backends.shared.goal_records import goal_kind

    try:
        goal_kind(value)
    except NotImplementedError:
        from GenADCS.backends.python.hardware.ADCS_subsystem.goals import Goal

        goal = _sample(value, rng)
        # Python goals may retain the sampler's arrays. Native goals already
        # own their vectors and need not support Python's deepcopy protocol.
        snapshot = copy.deepcopy(goal) if isinstance(goal, Goal) else goal
        return snapshot, _json_safe(goal)
    # A fixed native goal can be callable without exposing a signature.
    return value, _json_safe(value)


def _sample_orbit(value: Any, rng: np.random.Generator) -> Any:
    """Own the orbital state for this draw without copying its ephemeris."""
    orbit = _sample(value, rng)
    elements = getattr(orbit, "_keplerian_elements", None)
    if elements is not None:
        return orbit.from_keplerian(*elements, orbit.julian_date, orbit.ephemeris)

    snapshot = orbit.from_cartesian(
        np.array(orbit.position, copy=True),
        np.array(orbit.velocity, copy=True),
        orbit.julian_date,
        orbit.ephemeris,
    )
    # Standalone steps retain the sub-tick remainder of the Julian date.
    epoch = getattr(orbit, "_sgp4_epoch", None)
    if epoch is not None:
        snapshot._sgp4_epoch = epoch
    return snapshot


def _json_safe(value: Any) -> Any:
    """Convert NumPy scalars/arrays and simple objects into JSON-serializable values."""
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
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

    Arrays returned by samplers, including those in sampled goals and
    orbital states, are copied before the next draw. The sampled estimator
    prior follows the subsystem estimator into every ADCS mode that uses
    the same object. Independently constructed estimators keep their own
    priors.

    Solver timing overrides accept public and backend solver classes.
    Adaptive tolerances and step limits retain their original values.
    If the solver also specifies dynamics, they must agree with the
    nominal dynamics before sampling. Each trial then uses its own draw.

    Every field accepts either a callable ``fn(rng: np.random.Generator) ->
    value`` that draws a randomized value for each Monte Carlo run, or a fixed
    value that is reused for every run (mirroring 0.2.2). Short aliases ``q``
    (``attitude``), ``w`` (``rate``), and ``h`` (``wheel_momentum``) are
    supported for concise setup. ``dt`` and ``tf`` override the solver time
    step and duration per run.

    When a goal is drawn, the parameter log preserves its usual text in
    ``goal``. Recognized built-in goals also provide a ``goal_details`` entry
    with the class name, goal object's backend and configuration. Per-mode
    draws keep the mode names as keys. Replay uses the saved run configuration.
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

    # Solver timing overrides (seconds)
    dt: Sampler | float | None = None
    tf: Sampler | float | None = None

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
        if self.orbit is not None and self.julian_date is not None:
            raise ValueError("specify either orbit or julian_date")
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
    from GenADCS.backends.python.state.orbital_state import keplerian_to_cartesian

    return keplerian_to_cartesian((a, e, inc, raan, argp, nu), mu=mu)


# Dynamics models that capture satellite-geometry values at construction. Each
# maps the model class name to the MCConfig geometry fields it depends on
# (geometry-update keys, e.g. the 'cd' sampler rebuilds 'panels').
_GEOMETRY_MODEL_FIELDS: dict[str, tuple[str, ...]] = {
    "StaticGravityGradientModel": ("inertia",),
    "ProjectedAreaDragForceModel": ("panels", "center_of_mass"),
    "ProjectedAreaDragTorqueModel": ("panels", "center_of_mass"),
    "SentmanDragForceModel": ("panels", "center_of_mass"),
    "SentmanDragTorqueModel": ("panels", "center_of_mass"),
    "ProjectedAreaSRPForceModel": ("center_of_mass",),
    "ProjectedAreaSRPTorqueModel": ("center_of_mass",),
    "LunisolarForceModel": ("mass",),
    "ZonalForceModel": ("mass",),
}


def _rebuild_geometry_model(
    model: Any,
    geom: Any,
    geom_updates: dict[str, Any],
    environment: Any,
) -> Any:
    """Rebuild a dynamics model whose captured geometry values were redrawn."""
    fields = _GEOMETRY_MODEL_FIELDS.get(type(model).__name__)
    if fields is None or not any(field in geom_updates for field in fields):
        return model
    name = type(model).__name__
    if name == "ZonalForceModel":
        return type(model)(geom, environment, model.degrees)
    if name == "LunisolarForceModel":
        return type(model)(geom, model.ephemeris)
    if name in ("SentmanDragForceModel", "SentmanDragTorqueModel"):
        return type(model)(
            geom,
            gas_temperature=model.gas_temperature,
            wall_temperature=model.wall_temperature,
            accommodation=model.accommodation,
            molecular_mass_amu=model.molecular_mass_amu,
        )
    return type(model)(geom)


def _record_bias(drawn: Any) -> Any:
    """Keep numeric draws unchanged and snapshot a complete bias model by value."""
    if not hasattr(drawn, "std_bias"):
        return _json_safe(drawn)

    def values(field: Any) -> list[float]:
        return np.atleast_1d(np.asarray(field, dtype=float)).tolist()

    return {
        "bias": values(drawn.bias),
        "std_bias": values(drawn.std_bias),
        "bounds": [
            [v if np.isfinite(v) else None for v in values(limit)] for limit in drawn.bounds
        ],
        "drift_rate": values(drawn.drift_rate),
        "scale_factor_error": values(drawn.scale_factor_error),
    }


def _set_drawn_bias(sensor: Any, drawn: Any, index: int = 0) -> Any:
    """Rebuild just the changed device, including read-only native sensors."""
    from GenADCS.backends.python.bias.bias import Bias
    from GenADCS.backends.shared.sensor_records import StarTracker, build_sensor, lower_sensor

    record = lower_sensor(sensor, index)
    # A numeric draw keeps the configured drift, diffusion, bounds and gain.
    full = hasattr(drawn, "std_bias")
    model = drawn if full else getattr(record, "bias_model", None)
    offset = drawn.bias if full else drawn
    if model is None:
        bias = Bias(offset)
    else:
        bias = Bias(
            offset,
            model.std_bias,
            model.bounds,
            drift_rate=model.drift_rate,
            scale_factor_error=model.scale_factor_error,
        )
    bias = bias.broadcast_to(len(record.bias), owner=type(sensor).__name__)
    # A star tracker only stores its offset.
    result = build_sensor(
        type(sensor), record, bias=bias.bias if isinstance(record, StarTracker) else bias
    )
    for key in ("seed", "name"):
        if hasattr(sensor, key):
            setattr(result, key, getattr(sensor, key))
    return result


def _apply_mc_config(
    rng: np.random.Generator,
    satellite: Any,
    dynamics: Any,
    state: Any,
    config: MonteCarloConfig | None,
    mu: float = EARTH_MU_M3_S2,
    environment: Any = None,
    recorded: dict[str, Any] | None = None,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Materialize a single randomized ``(satellite, dynamics, state)`` tuple.

    ``recorded`` lets the caller keep the parameter record even when a sampler
    raises part way through, so the failure entry reports the draws made so far.
    """
    recorded = {} if recorded is None else recorded
    recorded.clear()
    if config is None:
        return satellite, dynamics, state, recorded

    # --- State: attitude, rate, internal, orbit ---
    attitude = state.attitude
    att_sampler = config._attitude_sampler
    rate_sampler = config._rate_sampler
    if att_sampler is not None or rate_sampler is not None:
        new_q = _sample(att_sampler, rng) if att_sampler is not None else attitude.orientation
        if att_sampler is not None:
            recorded["q"] = _json_safe(new_q)
        new_w = _sample(rate_sampler, rng) if rate_sampler is not None else attitude.rates
        if rate_sampler is not None:
            recorded["w"] = _json_safe(new_w)
        attitude = type(attitude)(orientation=new_q, rates=new_w)

    internal = state.internal
    wheel_sampler = config._wheel_sampler
    if wheel_sampler is not None:
        new_h = _sample(wheel_sampler, rng)
        recorded["h"] = _json_safe(new_h)
        internal = type(internal)(wheel_momentum=new_h)

    orbit = state.orbit
    if config.orbit is not None:
        orbit = _sample_orbit(config.orbit, rng)
        recorded["orbit_position"] = _json_safe(orbit.position)
        recorded["orbit_velocity"] = _json_safe(orbit.velocity)
        recorded["julian_date"] = float(orbit.julian_date)
    elif config.keplerian_elements is not None:
        elems = tuple(float(x) for x in _sample(config.keplerian_elements, rng))
        recorded["keplerian_elements"] = list(elems)
        if len(elems) != 6:
            raise ValueError(
                "keplerian_elements sampler must return 6 elements (a, e, i, raan, argp, nu)"
            )
        jd = (
            float(_sample(config.julian_date, rng))
            if config.julian_date is not None
            else float(orbit.julian_date)
        )
        if config.julian_date is not None:
            recorded["julian_date"] = jd
        pos, vel = _keplerian_to_cartesian(*elems, mu=mu)
        orbit = type(orbit).from_cartesian(pos, vel, julian_date=jd, ephemeris=orbit.ephemeris)
    elif (
        config.position is not None or config.velocity is not None or config.julian_date is not None
    ):
        pos = _sample(config.position, rng) if config.position is not None else orbit.position
        if config.position is not None:
            recorded["position"] = _json_safe(pos)
        vel = _sample(config.velocity, rng) if config.velocity is not None else orbit.velocity
        if config.velocity is not None:
            recorded["velocity"] = _json_safe(vel)
        jd = (
            float(_sample(config.julian_date, rng))
            if config.julian_date is not None
            else float(orbit.julian_date)
        )
        if config.julian_date is not None:
            recorded["julian_date"] = jd
        orbit = type(orbit).from_cartesian(pos, vel, julian_date=jd, ephemeris=orbit.ephemeris)

    # Native State objects use the same constructor but are not dataclasses.
    if is_dataclass(state):
        new_state = replace(state, attitude=attitude, orbit=orbit, internal=internal)
    else:
        new_state = type(state)(attitude, orbit, internal)

    # --- Satellite: geometry, panels, ADCS goals/sensors/estimator ---
    new_sat = satellite
    geom = satellite.geometry
    geom_updates: dict[str, Any] = {}
    if config.mass is not None:
        m = float(_sample(config.mass, rng))
        geom_updates["mass"] = m
        recorded["mass"] = m
    if config.inertia is not None:
        j = np.asarray(_sample(config.inertia, rng), dtype=np.float64)
        geom_updates["inertia"] = j
        recorded["inertia"] = _json_safe(j)
    if config.center_of_mass is not None:
        com = tuple(float(x) for x in _sample(config.center_of_mass, rng))
        geom_updates["center_of_mass"] = com
        recorded["center_of_mass"] = list(com)
    if config.cd is not None:
        cd_val = float(_sample(config.cd, rng))
        geom_updates["panels"] = [replace(p, cd=cd_val) for p in geom.panels]
        recorded["cd"] = cd_val
    if geom_updates:
        geom = replace(geom, **geom_updates)
        new_sat = replace(new_sat, geometry=geom)

    adcs = new_sat.adcs
    adcs_updates: dict[str, Any] = {}
    if config.goal is not None:
        from GenADCS.backends.shared.simulationresult.configuration.satellite_codec import (
            goal_summary,
        )

        sm = getattr(adcs, "state_machine", None)
        if sm is None:
            raise ValueError("MCConfig.goal requires satellite.adcs.state_machine")
        if isinstance(config.goal, dict):
            drawn_goals: dict[str, Any] = {}
            goal_text: dict[str, Any] = {}
            for mode_name, fn in config.goal.items():
                drawn_goals[mode_name], goal_text[mode_name] = _sample_goal(fn, rng)
            unknown = set(drawn_goals) - {m.name for m in sm.modes}
            if unknown:
                raise ValueError(f"unknown ADCS mode(s) in MCConfig.goal: {sorted(unknown)}")
            new_modes = [
                replace(m, goal=drawn_goals[m.name]) if m.name in drawn_goals else m
                for m in sm.modes
            ]
            recorded["goal"] = goal_text
            details = {k: goal_summary(v) for k, v in drawn_goals.items()}
            if any(value is not None for value in details.values()):
                recorded["goal_details"] = _json_safe(details)
        else:
            drawn_goal, recorded["goal"] = _sample_goal(config.goal, rng)
            new_modes = [
                replace(m, goal=drawn_goal) if m.name == sm.initial else m for m in sm.modes
            ]
            detail = goal_summary(drawn_goal)
            if detail is not None:
                recorded["goal_details"] = _json_safe(detail)
        adcs_updates["state_machine"] = replace(sm, modes=new_modes)

    if config.sensor_biases is not None:
        from .montecarlo_sensors import rebind_sensor_masks

        new_sensors = list(adcs.sensors)
        if isinstance(config.sensor_biases, dict):
            rec_biases: dict[str, Any] = {}
            recorded["sensor_biases"] = rec_biases
            for idx, fn in config.sensor_biases.items():
                b = _sample(fn, rng)
                rec_biases[str(idx)] = _record_bias(b)
                new_sensors[idx] = _set_drawn_bias(new_sensors[idx], b, idx)
        else:
            biases = list(_sample(config.sensor_biases, rng))
            recorded["sensor_biases"] = [_record_bias(b) for b in biases]
            if len(biases) != len(new_sensors):
                raise ValueError(f"expected {len(new_sensors)} sensor biases, got {len(biases)}")
            new_sensors = [_set_drawn_bias(s, biases[i], i) for i, s in enumerate(new_sensors)]
        adcs_updates["sensors"] = new_sensors
        new_sat = rebind_sensor_masks(new_sat, adcs_updates)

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
            eq = np.asarray(_sample(config.estimator_quaternion, rng), dtype=np.float64)
            if eq.shape != (4,) or not np.all(np.isfinite(eq)) or np.linalg.norm(eq) == 0:
                raise ValueError(
                    "estimator_quaternion must be a finite nonzero Hamilton 4-vector"
                )
            eq = np.ascontiguousarray(eq / np.linalg.norm(eq))
            est_copy.quaternion = eq
            recorded["estimator_quaternion"] = _json_safe(eq)
        if config.estimator_rate is not None:
            ew = np.asarray(_sample(config.estimator_rate, rng), dtype=np.float64)
            if ew.shape != (3,) or not np.all(np.isfinite(ew)):
                raise ValueError("estimator_rate must be a finite 3-vector")
            ew = np.ascontiguousarray(ew)
            est_copy.rate = ew
            recorded["estimator_rate"] = _json_safe(ew)
        if config.estimator_covariance is not None:
            ep = np.asarray(_sample(config.estimator_covariance, rng), dtype=np.float64)
            size = getattr(est, "COVARIANCE_SIZE", None)
            if size is not None:
                valid_shape = ep.shape == (size, size)
            else:
                valid_shape = (
                    ep.ndim == 2 and ep.shape[0] == ep.shape[1] and ep.shape[0] >= 6
                )
            if (
                not valid_shape
                or not np.all(np.isfinite(ep))
                or not np.allclose(ep, ep.T)
            ):
                raise ValueError(
                    "estimator_covariance must be a finite symmetric matrix"
                )
            if np.linalg.eigvalsh(ep).min() < -1e-12:
                raise ValueError("estimator_covariance must be positive semidefinite")
            ep = np.ascontiguousarray(ep)
            est_copy.covariance = ep
            recorded["estimator_covariance"] = _json_safe(ep)
        adcs_updates["estimator"] = est_copy
        # Keep explicit references to the same filter tied to this draw.
        # A distinct estimator, even with identical settings, owns its prior.
        sm = adcs_updates.get("state_machine", adcs.state_machine)
        if sm is not None and any(m.estimator is est for m in sm.modes):
            modes = [replace(m, estimator=est_copy) if m.estimator is est else m for m in sm.modes]
            adcs_updates["state_machine"] = replace(sm, modes=modes)

    if adcs_updates:
        new_sat = replace(new_sat, adcs=replace(adcs, **adcs_updates))

    # --- Dynamics: rebuild geometry-capturing models, then residual dipole ---
    new_dyn = dynamics
    if geom_updates:
        new_forces = [
            _rebuild_geometry_model(f, geom, geom_updates, environment)
            for f in dynamics.forces
        ]
        new_torques = [
            _rebuild_geometry_model(t, geom, geom_updates, environment)
            for t in dynamics.torques
        ]
        if new_forces != list(dynamics.forces) or new_torques != list(dynamics.torques):
            new_dyn = replace(dynamics, forces=new_forces, torques=new_torques)
    if config.residual_dipole is not None:
        dipole = np.asarray(_sample(config.residual_dipole, rng), dtype=np.float64)
        new_torques = []
        found = False
        for t in new_dyn.torques:
            if type(t).__name__ == "StaticResidualDipoleModel":
                new_torques.append(type(t)(dipole))
                found = True
            else:
                new_torques.append(t)
        if not found:
            raise ValueError("MCConfig.residual_dipole requires StaticResidualDipoleModel in dynamics.torques")
        new_dyn = replace(new_dyn, torques=new_torques)
        recorded["residual_dipole"] = _json_safe(dipole)

    if config.custom is not None:
        # The callback may edit nested devices in place. Copy all three inputs
        # together to retain shared geometry within the run and isolate draws.
        inputs = custom_inputs(new_sat, new_dyn, new_state)
        new_sat, new_dyn, new_state = config.custom(rng, *inputs)
        if new_sat is None or new_dyn is None or new_state is None:
            raise ValueError("MCConfig.custom must return a satellite, dynamics and state")

    return new_sat, new_dyn, new_state, recorded


def _parameter_rng(base_seed: int, trial: int) -> np.random.Generator:
    """Place the high words after the original pair of low words.

    SeedSequence expands integers into a variable number of 32-bit words.
    Without fixed positions, (seed=0, trial=1) and (seed=2**32, trial=0)
    supply the same entropy. Trailing zeros preserve the old 32-bit draws.
    """
    mask = 0xFFFF_FFFF
    words = [base_seed & mask, trial & mask, base_seed >> 32, trial >> 32]
    return np.random.default_rng(np.random.SeedSequence(words))


def _noise_seed(base_seed: int, slot: int) -> int:
    """Advance by ``slot`` noise streams, wrapping in unsigned 64-bit arithmetic.

    The odd stride permutes all 2**64 seeds. Run r starts at slot r*S for
    S satellites, so adding member offset i selects the unique slot r*S + i.
    """
    return (base_seed + slot * 0x9E3779B97F4A7C15) & 0xFFFF_FFFF_FFFF_FFFF


def _ensemble_solver(solver: Any, nominal: Sequence[Any], retime: bool) -> Any:
    """Validate nominal models once and prepare a solver for independent draws.

    A duplicate Solver.dynamics describes the design. After validation only
    the per-draw dynamics argument supplies models, including custom ones.
    Native solver wrappers cannot be updated with dataclasses.replace. For
    timing draws use the public wrappers understood by all three backends.
    """
    from GenADCS.backends.python.solver import AttitudeSolver, CoupledSolver, OrbitalSolver, Solver
    from GenADCS.backends.shared.validation import _validate_solver_dynamics

    for dynamics in nominal:
        _validate_solver_dynamics(solver, dynamics)

    embedded = getattr(solver, "dynamics", None)
    redundant = embedded is not None and bool(embedded.forces or embedded.torques)
    if not retime and not redundant:
        return solver

    def propagator(wrapper: Any) -> Any:
        prop = wrapper.propagator
        # Rebuild native handles so setting dt cannot leave an old native
        # clock behind. Ordinary Python propagators retain custom settings.
        if type(prop).__module__.startswith(("GenADCS.backends.cpp.", "GenADCS.backends.rust.")):
            from GenADCS.backends.shared.simulationresult.configuration import codecs

            return codecs.decode_propagator(codecs.encode_propagator(prop), "Python")
        return prop

    def coupled(inner: Any) -> CoupledSolver:
        return CoupledSolver(
            propagator(inner),
            tf=inner.tf,
            progress=False,
            progress_chunk_steps=inner.progress_chunk_steps,
        )

    if hasattr(solver, "propagator"):
        return solver if isinstance(solver, CoupledSolver) else coupled(solver)
    if solver.coupled is not None:
        return Solver(coupled=coupled(solver.coupled), progress=False)
    return Solver(
        orbital=OrbitalSolver(propagator(solver.orbital)),
        attitude=AttitudeSolver(propagator(solver.attitude)),
        tf=solver.tf,
        progress=False,
        progress_chunk_steps=solver.progress_chunk_steps,
        ignore_thruster_force=solver.ignore_thruster_force,
    )


def _copy_propagator_with_dt(propagator: Any, dt: float) -> Any:
    """Return a shallow copy of ``propagator`` with its time step set to ``dt``.

    A shallow copy preserves adaptive settings (``atol``, ``rtol``, ``max_step``,
    ``min_step``) and extra state (e.g. an SGP4 ``tle``) while replacing ``dt``.
    """
    new_propagator = copy.copy(propagator)
    new_propagator.dt = dt
    return new_propagator


def _retune_solver_dt(solver: Any, dt: float) -> Any:
    """Return ``solver`` with every propagator time step set to ``dt``.

    Handles both the coupled solver (single ``propagator``) and the separate
    orbital/attitude/coupled solver (each sub-solver carries a ``propagator``).
    """
    if hasattr(solver, "propagator"):
        return replace(solver, propagator=_copy_propagator_with_dt(solver.propagator, dt))
    updates: dict[str, Any] = {}
    for name in ("orbital", "attitude", "coupled"):
        sub_solver = getattr(solver, name, None)
        if sub_solver is not None:
            updates[name] = replace(
                sub_solver, propagator=_copy_propagator_with_dt(sub_solver.propagator, dt)
            )
    return replace(solver, **updates)


def _apply_timing(
    config: MonteCarloConfig | None,
    base_solver: Any,
    rng: np.random.Generator,
    recorded: dict[str, Any],
) -> Any:
    """Return the per-run solver with MCConfig ``dt``/``tf`` draws applied.

    ``dt`` rebuilds the propagator(s) so adaptive settings survive the redraw;
    ``tf`` rebuilds the solver so its duration revalidates. Both draws are
    recorded so the failure/parameter report shows the timing used.
    """
    if config is None or (config.dt is None and config.tf is None):
        return base_solver
    drawn_dt = float(_sample(config.dt, rng)) if config.dt is not None else None
    drawn_tf = float(_sample(config.tf, rng)) if config.tf is not None else None
    if drawn_dt is not None and (not np.isfinite(drawn_dt) or drawn_dt <= 0.0):
        raise ValueError("MCConfig.dt must be finite and positive seconds")
    if drawn_tf is not None and (not np.isfinite(drawn_tf) or drawn_tf < 0.0):
        raise ValueError("MCConfig.tf must be finite and nonnegative seconds")
    new_solver = base_solver
    if drawn_dt is not None:
        new_solver = _retune_solver_dt(new_solver, drawn_dt)
        recorded["dt"] = drawn_dt
    if drawn_tf is not None:
        coupled = getattr(new_solver, "coupled", None)
        if coupled is None:
            new_solver = replace(new_solver, tf=drawn_tf)
        else:
            # The CoupledSolver's tf is the one used, so drop the copy on the Solver.
            new_solver = replace(new_solver, coupled=replace(coupled, tf=drawn_tf), tf=None)
        recorded["tf"] = drawn_tf
    return new_solver


@dataclass(frozen=True, slots=True)
class _MCContext:
    simulate: Callable[..., SimulationResult]
    environment: Any
    solver: Any
    resultsformat: ResultsFormat | None
    backend: str
    models: tuple[Any, ...]
    is_constellation: bool
    estimator_overrides: tuple = ()
    onboard_inputs: FleetInputs = None


# Process workers receive this once on startup. Concurrent callers and thread
# workers each pass their ensemble's context explicitly.
_PROCESS_CONTEXT: _MCContext | None = None


def _init_mc_worker(context: _MCContext) -> None:
    global _PROCESS_CONTEXT
    _PROCESS_CONTEXT = context


def _mc_context(
    environment: Any,
    solver: Any,
    resultsformat: ResultsFormat | None,
    backend: str,
    is_constellation: bool,
    models: tuple[Any, ...],
    estimator_overrides: tuple = (),
    onboard_inputs: FleetInputs = None,
) -> _MCContext:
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
    return _MCContext(
        const_sim if is_constellation else single_sim,
        environment,
        solver,
        resultsformat,
        backend,
        models,
        is_constellation,
        estimator_overrides,
        onboard_inputs,
    )


def _exec_mc_case(case: tuple[Any, ...], context: _MCContext | None = None) -> SimulationResult:
    """Run one case using its per-run timing override when present."""
    if context is None:
        context = _PROCESS_CONTEXT
        if context is None:
            raise RuntimeError("Monte Carlo process worker was not initialized")
    c_sat, c_dyn, c_state, c_seed, _, c_solver = case
    return context.simulate(
        c_sat, context.environment, c_dyn, c_state,
        c_solver if c_solver is not None else context.solver,
        backend=context.backend, resultsformat=context.resultsformat, seed=c_seed,
        onboard_inputs=context.onboard_inputs,
        **model_arguments(context.models, c_sat, c_dyn, context.is_constellation),
        **override_arguments(context.estimator_overrides, c_sat, context.is_constellation),
    )


def _exec_mc_worker(case: tuple[Any, ...], context: _MCContext | None = None) -> SimulationResult:
    """Run one case in a pool. The workers already fill the processor."""
    with one_member_thread():
        return _exec_mc_case(case, context)


def _mute_progress(solver: Any) -> Any:
    """Return ``solver`` with per-run progress bars disabled.

    Worker runs each draw their own native progress bar, which garbles the
    shared terminal; the Monte Carlo run counter replaces them.
    """
    quiet = solver
    if getattr(quiet, "progress", False):
        try:
            quiet = copy.copy(quiet)
            quiet.progress = False
        except (AttributeError, TypeError):  # cannot be copied, or progress is read-only
            pass
    inner = getattr(quiet, "coupled", None)
    if inner is not None and getattr(inner, "progress", False):
        try:
            if quiet is solver:
                quiet = copy.copy(solver)
            inner = copy.copy(inner)
            inner.progress = False
            quiet.coupled = inner
        except (AttributeError, TypeError):
            pass
    return quiet


def _pool_context() -> Any:
    """Start method for the Python-backend process pool.

    Python 3.14 changed the Linux default from fork to forkserver, so
    passing no ``mp_context`` no longer guarantees that workers inherit
    the Numba kernels warmed by the first run. Ask for fork explicitly
    on Linux only; macOS and Windows keep their default (spawn) method
    and reuse the Numba file cache instead (forking on macOS is unsafe
    with system frameworks). Tests that need a spawned worker to prove
    the initializer patches this helper.
    """
    import multiprocessing
    import sys

    if sys.platform == "linux":
        return multiprocessing.get_context("fork")
    return multiprocessing.get_context()


def _set_native_interrupt(backend: str, value: bool) -> None:
    """Set the cooperative cancellation flag checked by native integration loops."""
    if backend == "C":
        from GenADCS.backends.cpp.propagation._separate import set_interrupted as set_separate
        from GenADCS.backends.cpp.propagation.coupled_propagators._coupled import set_interrupted as set_coupled

        set_separate(value)
        set_coupled(value)
    elif backend == "Rust":
        from GenADCS.backends.rust.propagation.coupled_propagators._coupled import set_interrupted

        set_interrupted(value)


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
    model_satellite: Any = None,
    model_satellites: Any = None,
    estimator_models: Any = None,
    onboard_inputs: FleetInputs = None,
) -> MonteCarloResult:
    """Run ``n_runs`` randomized simulations in parallel across any backend.

    Supports both single-satellite (``state`` is a ``State``) and constellation
    (``state`` is a ``Sequence[State]``) Monte Carlo ensembles.

    Hardware draws perturb the plant. Onboard calculations use the design
    supplied before sampling, with nominal sensor and thruster calibration.
    For a known calibration, pass a fixed ``model_satellite``. The explicit
    choice ``"as_built"`` gives the controller and estimators each sampled
    spacecraft. For fleets, ``model_satellites`` accepts one choice to
    broadcast or one per member. State and estimator-prior draws still apply.
    Use ``estimator_models`` as in ``simulate`` (one mapping or iterable of
    pairs per spacecraft for a fleet). Name estimators from the design.
    Each named model stays fixed. A pair with ``None`` uses the drawn plant.
    """
    if isinstance(n_runs, bool) or not isinstance(n_runs, int) or n_runs < 1:
        raise ValueError("n_runs must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    base_seed = int(seed)
    backend = normalize_backend(backend)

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
        for name, entries in (("satellite", sat_list), ("dynamics", dyn_list)):
            if len(entries) != n_sats:
                raise ValueError(f"expected {n_sats} {name} entries, got {len(entries)}")
        if isinstance(mc_config, Sequence):
            cfg_list: list[MonteCarloConfig | None] = list(mc_config)
            if len(cfg_list) != n_sats:
                raise ValueError(f"expected {n_sats} mc_config entries, got {len(cfg_list)}")
        else:
            cfg_list = [mc_config] * n_sats
    else:
        n_sats = 1
        if isinstance(mc_config, Sequence):
            raise TypeError("mc_config sequence is only valid for constellation simulations")

    if is_constellation:
        member_inputs(onboard_inputs, n_sats)
    elif onboard_inputs is not None and not isinstance(onboard_inputs, OnboardInputs):
        raise TypeError("onboard_inputs must be OnboardInputs")

    if n_runs * n_sats > 2**64:
        raise ValueError("n_runs * n_sats must not exceed 2**64 distinct noise seeds")

    if is_constellation:
        if model_satellite is not None:
            raise TypeError("use model_satellites for a constellation")
        models = ensemble_models(sat_list, dyn_list, cfg_list, model_satellites)
        overrides = prepare_overrides(sat_list, dyn_list, cfg_list, estimator_models, backend)
    else:
        if model_satellites is not None:
            raise TypeError("use model_satellite for a single satellite")
        models = ensemble_models([satellite], [dynamics], [mc_config], model_satellite)
        overrides = prepare_overrides(
            [satellite],
            [dynamics],
            [mc_config],
            None if estimator_models is None else [estimator_models],
            backend,
        )

    # Each timing field is shared across the constellation. The first config
    # that specifies a field supplies it, even if dt and tf come from different configs.
    if is_constellation:
        timing_config = MonteCarloConfig(
            dt=next((cfg.dt for cfg in cfg_list if cfg is not None and cfg.dt is not None), None),
            tf=next((cfg.tf for cfg in cfg_list if cfg is not None and cfg.tf is not None), None),
        )
    else:
        timing_config = mc_config
    retime = timing_config is not None and (
        timing_config.dt is not None or timing_config.tf is not None
    )
    solver = _ensemble_solver(solver, dyn_list if is_constellation else [dynamics], retime)
    base_solver = _mute_progress(solver)

    # Materialize deterministic per-run inputs before launching worker threads.
    mu = float(environment.planetary_body.gravitational_parameter)
    width = max(3, len(str(n_runs - 1)))
    cases: list[tuple[Any, ...]] = []
    config_failures: list[tuple[int, BaseException]] = []
    for r in range(n_runs):
        r_seed = _noise_seed(base_seed, r * n_sats)
        rng = _parameter_rng(base_seed, r)
        if is_constellation:
            r_sats, r_dyns, r_states = [], [], []
            r_params: dict[str, Any] = {}
            sub: dict[str, Any] = {}
            run_solver: Any = None
            try:
                for i, (s, d, st, cfg) in enumerate(zip(sat_list, dyn_list, state_list, cfg_list)):
                    sub = {}
                    ns, nd, nst, _ = _apply_mc_config(
                        rng, s, d, st, cfg, mu=mu, environment=environment,
                        recorded=sub,
                    )
                    r_sats.append(ns)
                    r_dyns.append(nd)
                    r_states.append(nst)
                    if sub:
                        r_params[f"sat_{i:03d}"] = sub
                run_solver = _apply_timing(timing_config, base_solver, rng, r_params)
            except Exception as exc:  # noqa: BLE001 - record the bad draw, go on
                config_failures.append((r, exc))
                if sub:
                    r_params[f"sat_{i:03d}"] = sub
                cases.append((None, None, None, r_seed, r_params, run_solver))
                continue
            cases.append((r_sats, r_dyns, r_states, r_seed, r_params, run_solver))
        else:
            rec: dict[str, Any] = {}
            run_solver = None
            try:
                ns, nd, nst, _ = _apply_mc_config(
                    rng, satellite, dynamics, state, mc_config, mu=mu,
                    environment=environment, recorded=rec,
                )
                run_solver = _apply_timing(timing_config, base_solver, rng, rec)
            except Exception as exc:  # noqa: BLE001 - record the bad draw, go on
                config_failures.append((r, exc))
                cases.append((None, None, None, r_seed, rec, run_solver))
                continue
            cases.append((ns, nd, nst, r_seed, rec, run_solver))

    context = _mc_context(
        environment,
        base_solver,
        resultsformat,
        backend,
        is_constellation,
        models,
        overrides,
        onboard_inputs,
    )

    runs: list[SimulationResult | None] = [None] * n_runs
    failures: list[dict[str, Any]] = []

    def _record_failure(idx: int, exc: BaseException) -> None:
        failures.append(
            {
                "index": idx,
                "run": f"run_{idx:0{width}d}",
                "seed": cases[idx][3],
                "error": type(exc).__name__,
                "message": str(exc),
                "traceback": "".join(
                    traceback.format_exception(type(exc), exc, exc.__traceback__)
                ),
                "parameters": cases[idx][4],
            }
        )

    def _record_cancelled(idx: int) -> None:
        failures.append(
            {
                "index": idx,
                "run": f"run_{idx:0{width}d}",
                "seed": cases[idx][3],
                "error": "KeyboardInterrupt",
                "message": "run cancelled",
                "traceback": "",
                "parameters": cases[idx][4],
            }
        )

    for r, exc in config_failures:
        _record_failure(r, exc)

    if max_workers == 1 or n_runs == 1:
        for r, case in enumerate(cases):
            if case[0] is not None:
                try:
                    runs[r] = _exec_mc_case(case, context)
                except Exception as exc:  # noqa: BLE001 - record the failed run, go on
                    _record_failure(r, exc)
            if progress:
                print(f"\rMonte Carlo ({backend}): {r + 1}/{n_runs}", end="", flush=True)
        if progress:
            print()
    else:
        start_idx = 0
        # Warm up Numba JIT/cache on the first run for the Python backend so
        # pool workers inherit compiled kernels (the explicit fork context
        # below) or reuse the file cache on spawn-only platforms.
        if backend == "Python":
            if cases[0][0] is not None:
                try:
                    runs[0] = _exec_mc_case(cases[0], context)
                except Exception as exc:  # noqa: BLE001 - record the failed run, go on
                    _record_failure(0, exc)
            start_idx = 1
            if progress:
                print(f"\rMonte Carlo ({backend}): 1/{n_runs}", end="", flush=True)

        completed = start_idx
        if start_idx < n_runs:
            # The Python backend runs in a process pool (the GIL otherwise
            # caps Numba scaling); native backends release the GIL, so threads
            # avoid per-task pickling.
            executor: Executor = (
                ProcessPoolExecutor(
                    max_workers=max_workers,
                    initializer=_init_mc_worker,
                    initargs=(context,),
                    mp_context=_pool_context(),
                )
                if backend == "Python"
                else ThreadPoolExecutor(max_workers=max_workers)
            )
            task_context = None if backend == "Python" else context
            shutdown_done = False
            try:
                futures = {
                    executor.submit(_exec_mc_worker, cases[r], task_context): r
                    for r in range(start_idx, n_runs)
                    if cases[r][0] is not None
                }
                for fut in as_completed(futures):
                    idx = futures[fut]
                    try:
                        runs[idx] = fut.result()
                    except KeyboardInterrupt:
                        raise
                    except Exception as exc:  # noqa: BLE001 - record the failed run, go on
                        _record_failure(idx, exc)
                    completed += 1
                    if progress:
                        print(f"\rMonte Carlo ({backend}): {completed}/{n_runs}", end="", flush=True)
            except KeyboardInterrupt:
                _set_native_interrupt(backend, True)
                for fut in futures:
                    fut.cancel()
                executor.shutdown(wait=True)
                shutdown_done = True
                _set_native_interrupt(backend, False)
                recorded = {entry["index"] for entry in failures}
                for idx in range(start_idx, n_runs):
                    if runs[idx] is None and idx not in recorded:
                        _record_cancelled(idx)
                raise
            finally:
                if not shutdown_done:
                    executor.shutdown()
        if progress:
            print()

    # A missing satellite is also the internal marker for a failed draw.
    # Never claim a complete replay when a worker skipped a trial.
    failed_indices = {entry["index"] for entry in failures}
    for idx, run in enumerate(runs):
        if run is None and idx not in failed_indices:
            _record_failure(idx, RuntimeError("Monte Carlo trial produced no result"))

    seeds = [case[3] for case in cases]
    params = [case[4] for case in cases]
    failures.sort(key=lambda entry: entry["index"])
    return MonteCarloResult.from_runs(
        runs,
        seeds=seeds,
        parameters=params if any(params) else None,
        failures=failures if failures else None,
    )
