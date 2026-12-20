"""Tests for MCConfig / MonteCarloConfig and multithreaded simulate_mc() across all backends."""

import numpy as np
import pytest

import GenADCS
from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    MCConfig,
    MonteCarloConfig,
    MonteCarloResult,
    OnboardInputs,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate_mc,
)
from GenADCS.backends.python.hardware import (
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import VectorGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.satellite_geometry.satellite_panel import SatellitePanel
from GenADCS.backends.python.dynamics.drag_model.projected_area import ProjectedAreaDragForceModel
from GenADCS.backends.python.dynamics.srp_model.projected_area import ProjectedAreaSRPForceModel
from GenADCS.backends.python.dynamics.gravity_gradient_model.static import StaticGravityGradientModel
from GenADCS.backends.python.dynamics.residual_dipole_model.static import StaticResidualDipoleModel
from GenADCS.backends.python.dynamics.third_body_model.lunisolar import LunisolarForceModel
from GenADCS.backends.python.environment.atmosphere import NRLMSISE00
from GenADCS.backends.python.environment.ephemeris import DE421
from GenADCS.backends.python.environment.magnetic_field_model import IGRF14

# Some runs here end between recorded rows. The tf-grid warning itself is
# tested in tests/conformance/propagation/test_tf_record_grid_warning.py.
pytestmark = pytest.mark.filterwarnings("ignore:Solver tf = .* recording interval:UserWarning")


_POINTING_INPUTS = OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="ideal")


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _make_setup():
    inertia = np.diag([0.25, 0.22, 0.18])
    geom = SatelliteGeometry(mass=12.0, inertia=inertia, panels=[])
    wheels = [
        ReactionWheel(position=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0), rotational_inertia=5e-6, max_momentum=0.5, max_torque=0.05),
        ReactionWheel(position=(0.0, 0.0, 0.0), orientation=(0.0, 1.0, 0.0), rotational_inertia=5e-6, max_momentum=0.5, max_torque=0.05),
        ReactionWheel(position=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 1.0), rotational_inertia=5e-6, max_momentum=0.5, max_torque=0.05),
    ]
    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.01, kd=0.2),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    sm = ADCSStateMachine(
        initial="point",
        modes=[ADCSMode("point", goal=VectorGoal((1.0, 0.0, 0.0)), controller=ctrl)],
    )
    sat = Satellite(
        geometry=geom,
        adcs=ADCSSubsystem(N=1, reaction_wheels=wheels, state_machine=sm),
    )
    env = Environment(planetary_body=Earth())
    dyn = DynamicsConfig()
    state = State(
        attitude=AttitudeState(orientation=np.array([1.0, 0.0, 0.0, 0.0]), rates=np.array([0.0, 0.0, 0.0])),
        orbit=OrbitalState.from_cartesian(
            position=np.array([7000e3, 0.0, 0.0]),
            velocity=np.array([0.0, 7546.0, 0.0]),
            julian_date=2460000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    solver = CoupledSolver(propagator=CoupledRK4Propagator(dt=0.5), tf=5.0)
    rf = ResultsFormat(satellite_attitude=True, satellite_rate=True, satellite_wheel_momenta=True, satellite_position=True)
    return sat, env, dyn, state, solver, rf


def test_mcconfig_alias_and_exports() -> None:
    assert MCConfig is MonteCarloConfig
    assert GenADCS.MCConfig is MonteCarloConfig
    assert GenADCS.simulate_mc is simulate_mc


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_simulate_mc_all_backends_and_determinism(backend: str, tmp_path) -> None:
    sat, env, dyn, state, solver, rf = _make_setup()
    mc_cfg = MCConfig(
        w=lambda rng: _normalize(rng.standard_normal(3)) * (rng.uniform(0.1, 1.0) * np.pi / 180.0),
        q=lambda rng: _normalize(rng.standard_normal(4)),
        h=lambda rng: rng.uniform(-0.0001, 0.0001, size=3),
        goal=lambda rng: VectorGoal(inertial_vector=_normalize(rng.standard_normal(3))),
        keplerian_elements=lambda rng: (
            7000e3 + rng.uniform(-10e3, 10e3),
            0.001,
            0.5,
            0.0,
            0.0,
            rng.uniform(0.0, 2.0 * np.pi),
        ),
        mass=lambda rng: rng.uniform(10.0, 14.0),
    )

    res_par = simulate_mc(
        sat, env, dyn, state, solver, mc_cfg,
        n_runs=4, backend=backend, resultsformat=rf, seed=123, max_workers=4,
        onboard_inputs=_POINTING_INPUTS,
    )
    res_seq = simulate_mc(
        sat, env, dyn, state, solver, mc_cfg,
        n_runs=4, backend=backend, resultsformat=rf, seed=123, max_workers=1,
        onboard_inputs=_POINTING_INPUTS,
    )

    assert isinstance(res_par, MonteCarloResult)
    assert len(res_par) == 4
    assert res_par.backend == backend
    assert res_par.parameters is not None
    assert "keplerian_elements" in res_par.parameters["run_000"]

    for r in range(4):
        np.testing.assert_allclose(
            res_par[r].satellites["sat_000"].satellite_attitude,
            res_seq[r].satellites["sat_000"].satellite_attitude,
            rtol=0, atol=0,
        )

    # Different runs have different initial conditions / trajectories
    assert not np.allclose(
        res_par[0].satellites["sat_000"].satellite_position[0],
        res_par[1].satellites["sat_000"].satellite_position[0],
    )

    # HDF5 roundtrip
    h5_path = tmp_path / f"mc_{backend}.h5"
    res_par.save(h5_path)
    loaded = MonteCarloResult.load(h5_path)
    assert len(loaded) == 4
    np.testing.assert_allclose(
        loaded[2].satellites["sat_000"].satellite_wheel_momenta,
        res_par[2].satellites["sat_000"].satellite_wheel_momenta,
    )


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_simulate_mc_constellation(backend: str) -> None:
    sat, env, dyn, state, solver, rf = _make_setup()
    states = [
        state,
        State(
            attitude=AttitudeState(orientation=np.array([1.0, 0.0, 0.0, 0.0]), rates=np.zeros(3)),
            orbit=OrbitalState.from_cartesian(
                position=np.array([0.0, 7100e3, 0.0]),
                velocity=np.array([-7493.0, 0.0, 0.0]),
                julian_date=2460000.5,
            ),
            internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
        ),
    ]
    mc_cfg = MCConfig(
        w=lambda rng: rng.uniform(-0.01, 0.01, size=3),
        q=lambda rng: _normalize(rng.standard_normal(4)),
    )

    res = simulate_mc(
        sat, env, dyn, states, solver, mc_cfg,
        n_runs=3, backend=backend, resultsformat=rf, seed=7, max_workers=2,
        onboard_inputs=_POINTING_INPUTS,
    )
    assert len(res) == 3
    for run in res:
        assert set(run.satellites) == {"sat_000", "sat_001"}


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_simulate_mc_fixed_values_and_timing(backend: str) -> None:
    """Fixed (non-callable) fields and ``dt``/``tf`` overrides apply per run."""
    sat, env, dyn, state, solver, rf = _make_setup()
    mc_cfg = MCConfig(mass=13.0, dt=0.25, tf=2.5)
    res = simulate_mc(
        sat, env, dyn, state, solver, mc_cfg,
        n_runs=2, backend=backend, resultsformat=rf, seed=3, max_workers=1,
        onboard_inputs=_POINTING_INPUTS,
    )
    params = res.parameters["run_000"]
    assert params["mass"] == 13.0
    assert params["dt"] == 0.25
    assert params["tf"] == 2.5
    # tf=2.5 with dt=0.25 -> 10 full steps -> 11 samples (initial + every step).
    rows = res[0].satellites["sat_000"].satellite_attitude.shape[0]
    assert rows == 11


def test_simulate_mc_fixed_goal_value() -> None:
    """A fixed ``Goal`` (callable with a different arity) is reused, not drawn."""
    sat, env, dyn, state, solver, rf = _make_setup()
    mc_cfg = MCConfig(goal=VectorGoal((0.0, 1.0, 0.0)))
    res = simulate_mc(
        sat, env, dyn, state, solver, mc_cfg,
        n_runs=1, backend="C", resultsformat=rf, seed=1, max_workers=1,
        onboard_inputs=_POINTING_INPUTS,
    )
    assert "goal" in res.parameters["run_000"]


def test_simulate_mc_dt_tf_draws_recorded() -> None:
    """``dt``/``tf`` callable draws are recorded and change the sample count."""
    sat, env, dyn, state, solver, rf = _make_setup()
    mc_cfg = MCConfig(
        dt=lambda rng: rng.uniform(0.2, 0.3),
        tf=lambda rng: rng.uniform(1.6, 2.4),
    )
    res = simulate_mc(
        sat, env, dyn, state, solver, mc_cfg,
        n_runs=3, backend="Python", resultsformat=rf, seed=5, max_workers=2,
        onboard_inputs=_POINTING_INPUTS,
    )
    for run_key, params in res.parameters.items():
        dt, tf = params["dt"], params["tf"]
        assert 0.2 <= dt <= 0.3 and 1.6 <= tf <= 2.4
        rows = res[run_key].satellites["sat_000"].satellite_attitude.shape[0]
        assert rows == int(np.floor(tf / dt)) + 1


def test_simulate_mc_failure_collection() -> None:
    """Per-run exceptions are collected in ``failures`` with original indices."""
    sat, env, dyn, state, solver, rf = _make_setup()

    def boom(rng, s, d, st):
        raise ValueError("boom")

    res = simulate_mc(
        sat, env, dyn, state, solver, MCConfig(custom=boom),
        n_runs=3, backend="Python", resultsformat=rf, seed=0, max_workers=2,
        onboard_inputs=_POINTING_INPUTS,
    )
    assert len(res) == 0
    assert res.failures is not None and len(res.failures) == 3
    assert [entry["index"] for entry in res.failures] == [0, 1, 2]
    assert all(entry["error"] == "ValueError" for entry in res.failures)
    assert res.N is None and res.backend is None and res.epoch_jd is None

    def flaky(rng, s, d, st):
        if rng.random() < 0.5:
            raise RuntimeError("flaky")
        return s, d, st

    res2 = simulate_mc(
        sat, env, dyn, state, solver, MCConfig(custom=flaky),
        n_runs=6, backend="Python", resultsformat=rf, seed=11, max_workers=2,
        onboard_inputs=_POINTING_INPUTS,
    )
    ok = {int(key.split("_")[1]) for key in res2.runs}
    failed = {entry["index"] for entry in (res2.failures or [])}
    assert ok | failed == set(range(6))
    assert not (ok & failed)


def test_simulate_mc_seed_full_64_bit_range() -> None:
    """Seeds at and above 2**63 are preserved (no 63-bit mask aliasing)."""
    sat, env, dyn, state, solver, rf = _make_setup()
    res_high = simulate_mc(
        sat, env, dyn, state, solver, n_runs=2, backend="Python",
        seed=2**63, max_workers=1,
        onboard_inputs=_POINTING_INPUTS,
    )
    res_low = simulate_mc(
        sat, env, dyn, state, solver, n_runs=2, backend="Python",
        seed=2**62, max_workers=1,
        onboard_inputs=_POINTING_INPUTS,
    )
    assert res_high.seeds["run_000"] == 2**63
    assert res_high.seeds["run_001"] != res_low.seeds["run_001"]
    assert all(0 <= seed < 2**64 for seed in res_high.seeds.values())


def test_simulate_mc_np_int64_indexing() -> None:
    """MonteCarloResult indexing accepts plain and NumPy integer keys."""
    sat, env, dyn, state, solver, rf = _make_setup()
    res = simulate_mc(
        sat, env, dyn, state, solver, n_runs=2, backend="Python",
        seed=0, max_workers=1,
        onboard_inputs=_POINTING_INPUTS,
    )
    assert res[np.int64(0)] is res[0]
    assert res[np.int64(1)] is res[1]
    assert res["run_000"] is res[0]


def _make_rich_setup():
    """Setup exercising every MCConfig field: geometry models, sensors, MEKF."""
    panel = SatellitePanel(
        position=(0.5, 0.0, 0.0), orientation=(0.0, 0.0, 0.0), dimensions=(1.0, 1.0), cd=2.2
    )
    geom = SatelliteGeometry(
        mass=10.0,
        inertia=np.diag([0.25, 0.22, 0.18]),
        panels=[panel],
        center_of_mass=(0.1, 0.0, 0.0),
    )
    wheels = [
        ReactionWheel(
            position=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0), rotational_inertia=5e-6,
            max_momentum=0.5, max_torque=0.05,
        ),
        ReactionWheel(
            position=(0.0, 0.0, 0.0), orientation=(0.0, 1.0, 0.0), rotational_inertia=5e-6,
            max_momentum=0.5, max_torque=0.05,
        ),
        ReactionWheel(
            position=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 1.0), rotational_inertia=5e-6,
            max_momentum=0.5, max_torque=0.05,
        ),
    ]
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    mags = [
        Magnetometer(
            position=np.zeros(3), orientation=identity, misalignment=identity,
            saturation_value=1.0, noise=1e-30 * np.eye(3), bias=np.zeros(3),
        )
    ]
    gyros = [
        Gyroscope(
            position=np.zeros(3), orientation=identity, misalignment=identity,
            saturation_value=1.0, noise=1e-30 * np.eye(3), bias=np.zeros(3),
        )
    ]
    est = AttitudeMEKF(
        identity, np.zeros(3), np.eye(6) * 1e-6, 1e-12,
        record=("estimated_attitude", "estimated_rate"),
    )
    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.01, kd=0.2),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    sm = ADCSStateMachine(
        initial="point",
        modes=[ADCSMode("point", goal=VectorGoal((1.0, 0.0, 0.0)), controller=ctrl)],
    )
    sat = Satellite(
        geometry=geom,
        adcs=ADCSSubsystem(N=1, reaction_wheels=wheels, sensors=mags + gyros,
                           estimator=est, state_machine=sm),
    )
    ephemeris = DE421()
    env = Environment(
        planetary_body=Earth(), ephemeris=ephemeris,
        magnetic_field=IGRF14(), atmosphere=NRLMSISE00(),
    )
    dyn = DynamicsConfig(
        forces=[
            LunisolarForceModel(geom, ephemeris),
            ProjectedAreaDragForceModel(geom),
            ProjectedAreaSRPForceModel(geom),
        ],
        torques=[
            StaticGravityGradientModel(geom),
            StaticResidualDipoleModel(np.array([1e-4, 0.0, 0.0])),
        ],
    )
    state = State(
        attitude=AttitudeState(orientation=identity, rates=np.zeros(3)),
        orbit=OrbitalState.from_cartesian(
            position=np.array([7000e3, 0.0, 0.0]),
            velocity=np.array([0.0, 7546.0, 0.0]),
            julian_date=2460000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    solver = CoupledSolver(propagator=CoupledRK4Propagator(dt=0.5), tf=5.0, progress=False)
    rf = ResultsFormat(
        satellite_attitude=True, satellite_rate=True,
        satellite_wheel_momenta=True, satellite_position=True,
    )
    return sat, env, dyn, state, solver, rf


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_simulate_mc_every_field_draw_reaches_the_run(backend: str) -> None:
    """One draw per MCConfig field; each recorded value lands in the run.

    Geometry draws rebuild the models that capture them (drag/SRP/GG/lunisolar),
    so the rebuilt models must hold the drawn values, not the originals.
    """
    sat, env, dyn, state, solver, rf = _make_rich_setup()
    captured: dict[str, object] = {}

    def capture(rng, s, d, st):
        captured["sat"] = s
        captured["dyn"] = d
        captured["state"] = st
        return s, d, st

    drawn_mass = 11.0
    drawn_inertia = np.diag([0.30, 0.26, 0.21])
    drawn_com = np.array([0.05, 0.02, -0.01])
    drawn_cd = 2.35
    drawn_dipole = np.array([-5e-5, 8e-5, 3e-5])
    drawn_mag_bias = np.array([1.5e-3, -2.0e-3, 4.0e-4])
    drawn_gyro_bias = np.array([-1.0e-3, 2.5e-3, 0.5e-3])
    drawn_q = _normalize(np.array([0.3, 0.5, 0.6, 0.7]))
    drawn_w = np.array([0.002, -0.003, 0.001])
    drawn_h = np.array([1e-4, -2e-4, 5e-5])
    drawn_pos = np.array([7050e3, 100e3, 0.0])
    drawn_vel = np.array([0.0, 7500.0, 50.0])
    drawn_jd = 2460001.25
    drawn_eq = _normalize(np.array([0.4, 0.4, 0.6, 0.5]))
    drawn_ew = np.array([0.001, 0.002, -0.001])
    drawn_p = np.eye(6) * 2e-7

    mc_cfg = MCConfig(
        q=lambda rng: drawn_q,
        w=lambda rng: drawn_w,
        h=lambda rng: drawn_h,
        position=lambda rng: drawn_pos,
        velocity=lambda rng: drawn_vel,
        julian_date=lambda rng: drawn_jd,
        mass=lambda rng: drawn_mass,
        inertia=lambda rng: drawn_inertia,
        center_of_mass=lambda rng: drawn_com,
        cd=lambda rng: drawn_cd,
        residual_dipole=lambda rng: drawn_dipole,
        sensor_biases={
            0: lambda rng: drawn_mag_bias,
            1: lambda rng: drawn_gyro_bias,
        },
        estimator_quaternion=lambda rng: drawn_eq,
        estimator_rate=lambda rng: drawn_ew,
        estimator_covariance=lambda rng: drawn_p,
        custom=capture,
    )
    res = simulate_mc(
        sat, env, dyn, state, solver, mc_cfg,
        n_runs=1, backend=backend, resultsformat=rf, seed=17, max_workers=1,
        onboard_inputs=OnboardInputs(orbit="ideal", wheel_momentum="ideal"),
    )
    assert res.failures is None or not res.failures
    params = res.parameters["run_000"]
    np.testing.assert_allclose(params["mass"], drawn_mass)
    np.testing.assert_allclose(params["inertia"], drawn_inertia)
    np.testing.assert_allclose(params["center_of_mass"], drawn_com)
    np.testing.assert_allclose(params["cd"], drawn_cd)
    np.testing.assert_allclose(params["residual_dipole"], drawn_dipole)
    np.testing.assert_allclose(params["sensor_biases"]["0"], drawn_mag_bias)
    np.testing.assert_allclose(params["sensor_biases"]["1"], drawn_gyro_bias)
    np.testing.assert_allclose(params["estimator_quaternion"], drawn_eq)
    np.testing.assert_allclose(params["estimator_rate"], drawn_ew)
    np.testing.assert_allclose(params["estimator_covariance"], drawn_p)
    np.testing.assert_allclose(params["position"], drawn_pos)
    np.testing.assert_allclose(params["velocity"], drawn_vel)
    np.testing.assert_allclose(params["julian_date"], drawn_jd)

    # The rebuilt geometry-capturing models hold the drawn values, not the ones
    # baked in at construction.
    new_sat = captured["sat"]
    new_dyn = captured["dyn"]
    new_state = captured["state"]
    np.testing.assert_allclose(new_sat.geometry.mass, drawn_mass)
    np.testing.assert_allclose(new_sat.geometry.inertia, drawn_inertia)
    np.testing.assert_allclose(new_sat.geometry.center_of_mass, drawn_com)
    mag, gyro = new_sat.adcs.sensors
    np.testing.assert_allclose(mag.bias, drawn_mag_bias)
    np.testing.assert_allclose(gyro.bias, drawn_gyro_bias)
    gg = next(m for m in new_dyn.torques if type(m).__name__ == "StaticGravityGradientModel")
    np.testing.assert_allclose(gg.inertia_b, drawn_inertia)
    dipole = next(
        m for m in new_dyn.torques if type(m).__name__ == "StaticResidualDipoleModel"
    )
    np.testing.assert_allclose(dipole.dipole_b, drawn_dipole)
    drag = next(
        m for m in new_dyn.forces if type(m).__name__ == "ProjectedAreaDragForceModel"
    )
    np.testing.assert_allclose(drag.drag_coefficients, np.full_like(drag.drag_coefficients, drawn_cd))
    # Initial conditions land on the state the run integrates.
    np.testing.assert_allclose(new_state.attitude.orientation, drawn_q)
    np.testing.assert_allclose(new_state.attitude.rates, drawn_w)
    np.testing.assert_allclose(new_state.internal.wheel_momentum, drawn_h)
    np.testing.assert_allclose(new_state.orbit.position, drawn_pos)
    np.testing.assert_allclose(new_state.orbit.velocity, drawn_vel)
    np.testing.assert_allclose(new_state.orbit.julian_date, drawn_jd)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("keyed", [True, False])
def test_drawn_goal_summary_keeps_old_text(
    tmp_path_factory: pytest.TempPathFactory, keyed: bool, backend: str
) -> None:
    import json

    sat, env, dyn, state, solver, rf = _make_setup()
    goal = VectorGoal([0.0, 1.0, 0.0], body_axis=[1.0, 0.0, 0.0])
    draws = 0

    def draw(_rng: np.random.Generator) -> VectorGoal:
        nonlocal draws
        draws += 1
        return goal

    result = simulate_mc(
        sat,
        env,
        dyn,
        state,
        solver,
        MCConfig(goal={"point": draw} if keyed else draw),
        onboard_inputs=_POINTING_INPUTS,
        n_runs=1,
        backend=backend,
        resultsformat=rf,
        seed=1,
        max_workers=1,
    )
    assert result.parameters is not None
    params = result.parameters["run_000"]
    assert draws == 1
    assert params["goal"] == ({"point": repr(goal)} if keyed else repr(goal))
    desc = params["goal_details"]["point"] if keyed else params["goal_details"]
    assert desc["name"] == "VectorGoal"
    assert desc["backend"] == "Python"
    assert desc["config"]["inertial_vector"] == [0.0, 1.0, 0.0]
    assert desc["config"]["body_axis"] == [1.0, 0.0, 0.0]
    assert json.loads(json.dumps(params, allow_nan=False)) == params
    file = tmp_path_factory.mktemp("summary") / "draw.h5"
    result.save(file)
    loaded = MonteCarloResult.load(file)
    assert loaded.parameters is not None
    assert loaded.parameters["run_000"] == params

    # Older parameter logs lack the summary. Both paths replay the stored inputs.
    if keyed:
        del loaded.parameters["run_000"]["goal_details"]
    replay = loaded.rerun()
    assert replay.parameters == loaded.parameters
    assert draws == 1
    for field, expected in result[0].satellites["sat_000"].fields.items():
        np.testing.assert_array_equal(replay[0].satellites["sat_000"].fields[field], expected)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_summarize_builtin_goal_only(backend: str) -> None:
    from GenADCS.backends.shared.simulationresult.configuration import satellite_codec

    cls = satellite_codec.resolve(backend, "NadirGoal")
    assert cls is not None
    summary = satellite_codec.goal_summary(cls())
    assert summary is not None
    assert summary["backend"] == backend
    assert summary["name"] == "NadirGoal"
    np.testing.assert_array_equal(summary["config"]["boresight"], [0.0, 0.0, 1.0])
    fake = type("NadirGoal", (), {})
    assert satellite_codec.goal_summary(fake()) is None
