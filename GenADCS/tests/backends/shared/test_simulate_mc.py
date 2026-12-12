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
    )
    res_seq = simulate_mc(
        sat, env, dyn, state, solver, mc_cfg,
        n_runs=4, backend=backend, resultsformat=rf, seed=123, max_workers=1,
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
    )
    res_low = simulate_mc(
        sat, env, dyn, state, solver, n_runs=2, backend="Python",
        seed=2**62, max_workers=1,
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
    )
    assert res[np.int64(0)] is res[0]
    assert res[np.int64(1)] is res[1]
    assert res["run_000"] is res[0]
