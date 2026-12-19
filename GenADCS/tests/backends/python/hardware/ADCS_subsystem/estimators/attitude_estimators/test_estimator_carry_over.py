"""Covariance carry-over across estimator switches (Python backend).

Expected values come from hand-written quaternion maps differentiated
numerically and from the import rules, never from the code under test.
"""

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    AttitudeEKF,
    AttitudeMEKF,
    AttitudeQUEST,
    AugmentedAttitudeMEKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.handoff import (
    carry_estimate_arrays,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    GYRO_VALID,
    EstimatorTable,
    live_trace,
    new_estimator_work,
    switch_estimator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
NO_META = np.zeros(8, dtype=np.int64)
NO_MAP = np.full((0, 2), -1, dtype=np.int64)


def _multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.concatenate(
        ([a[0] * b[0] - a[1:] @ b[1:]], a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:]))
    )


def _exp(v: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(v)
    if angle == 0.0:
        return IDENTITY.copy()
    return np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) * v / angle))


def _spd(n: int, seed: int, scale: float) -> np.ndarray:
    a = np.random.default_rng(seed).normal(size=(n, n))
    return scale * (a @ a.T / n + 0.1 * np.eye(n))


def _lift(q_hat: np.ndarray) -> np.ndarray:
    """7x6 d[q, w]/d[dtheta, w] of q = exp(dtheta) (x) q_hat, by central differences."""
    lift = np.zeros((7, 6))
    step = 1e-6
    for k in range(3):
        e = np.zeros(3)
        e[k] = step
        lift[:4, k] = (_multiply(_exp(e), q_hat) - _multiply(_exp(-e), q_hat)) / (2 * step)
    lift[4:, 3:] = np.eye(3)
    return lift


Q_HAT = _exp(np.array([0.3, -0.7, 1.1]))
W_HAT = np.array([0.01, -0.02, 0.03])


def _carry(src, dst):
    """Run the switch kernel; ``src``/``dst`` are (full, q, w, aug, p, meta, map)."""
    carry_estimate_arrays(*src, *dst)
    return dst


def test_mekf_to_ekf_is_the_jacobian_lift() -> None:
    p6 = _spd(6, 1, 1e-3)
    source = (False, Q_HAT.copy(), W_HAT.copy(), np.zeros(0), p6, NO_META, NO_MAP)
    target = (True, IDENTITY.copy(), np.zeros(3), np.zeros(0), np.eye(7), NO_META, NO_MAP)
    _carry(source, target)
    _, q, w, _, p7, _, _ = target
    np.testing.assert_allclose(q, Q_HAT, atol=1e-15)
    np.testing.assert_allclose(w, W_HAT, atol=1e-15)
    lift = _lift(Q_HAT)
    np.testing.assert_allclose(p7, lift @ p6 @ lift.T, rtol=1e-6, atol=1e-12)


def test_ekf_to_mekf_recovers_the_tangent_covariance() -> None:
    p6 = _spd(6, 2, 1e-3)
    lift = _lift(Q_HAT)
    source = (True, Q_HAT.copy(), W_HAT.copy(), np.zeros(0), lift @ p6 @ lift.T, NO_META, NO_MAP)
    target = (False, IDENTITY.copy(), np.zeros(3), np.zeros(0), np.eye(6), NO_META, NO_MAP)
    _carry(source, target)
    np.testing.assert_allclose(target[4], p6, rtol=1e-6, atol=1e-12)


def test_nonfinite_blocks_keep_the_prior_and_the_means_carry() -> None:
    # A QUEST tick without a solution: NaN attitude block, finite rate block.
    source_p = np.full((6, 6), np.nan)
    source_p[3:, 3:] = np.diag([1e-8, 2e-8, 3e-8])
    source_p[:3, 3:] = 0.0
    source_p[3:, :3] = 0.0
    prior = _spd(6, 3, 1e-2)
    source = (False, Q_HAT.copy(), W_HAT.copy(), np.zeros(0), source_p, NO_META, NO_MAP)
    target = (False, IDENTITY.copy(), np.zeros(3), np.zeros(0), prior.copy(), NO_META, NO_MAP)
    _carry(source, target)
    _, q, w, _, p, _, _ = target
    np.testing.assert_allclose(q, Q_HAT, atol=1e-15)
    np.testing.assert_allclose(w, W_HAT, atol=1e-15)
    np.testing.assert_array_equal(p[:3, :3], prior[:3, :3])
    np.testing.assert_array_equal(p[3:, 3:], source_p[3:, 3:])
    np.testing.assert_array_equal(p[:3, 3:], 0.0)
    np.testing.assert_array_equal(p[3:, :3], 0.0)


def _augmented() -> tuple[AugmentedAttitudeMEKF, list]:
    sensors = [
        Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-14, np.zeros(3)),
        Gyroscope(
            np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-8, np.zeros(3),
            estimate_bias=True,
        ),
    ]
    prior = _spd(9, 4, 1e-3)
    estimator = AugmentedAttitudeMEKF(
        IDENTITY, np.zeros(3), prior, 1e-8,
        sensor_bias_psd=1e-12, initial_sensor_bias=np.array([1e-4, -2e-4, 3e-4]),
    )
    return estimator, sensors


def test_plain_to_augmented_keeps_the_bias_prior_and_back_drops_it() -> None:
    estimator, sensors = _augmented()
    aug0, _, meta, bias_map, _ = estimator.build_augmented_config(sensors)
    prior = estimator.covariance.copy()
    p6 = _spd(6, 5, 1e-4)
    source = (False, Q_HAT.copy(), W_HAT.copy(), np.zeros(0), p6, NO_META, NO_MAP)
    target = (False, IDENTITY.copy(), np.zeros(3), aug0.copy(), prior.copy(), meta, bias_map)
    _carry(source, target)
    _, q, w, aug, p9, _, _ = target
    np.testing.assert_allclose(q, Q_HAT, atol=1e-15)
    np.testing.assert_array_equal(aug, aug0)
    np.testing.assert_array_equal(p9[:6, :6], p6)
    np.testing.assert_array_equal(p9[6:, 6:], prior[6:, 6:])
    np.testing.assert_array_equal(p9[:6, 6:], 0.0)
    # Back to a plain filter: the bias block is dropped, the rest copied.
    back = (False, IDENTITY.copy(), np.zeros(3), np.zeros(0), np.eye(6), NO_META, NO_MAP)
    _carry((False, q, w, aug, p9, meta, bias_map), back)
    np.testing.assert_array_equal(back[4], p9[:6, :6])


def test_table_keeps_one_size_per_row_and_one_object_per_row() -> None:
    estimator, sensors = _augmented()
    table = EstimatorTable(sensors=sensors)
    mekf = AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-3, 1e-8)
    ekf = AttitudeEKF(IDENTITY, np.zeros(3), np.eye(7) * 1e-3, 1e-8)
    rows = [table.register(e) for e in (mekf, ekf, estimator, AttitudeQUEST(), mekf)]
    assert rows == [1, 2, 3, 4, 1]
    runtime = table.to_runtime()
    assert runtime.p_dims.tolist() == [6, 6, 7, 9, 6]
    assert runtime.aug_lens.tolist() == [0, 0, 0, 3, 0]
    # Every row keeps its own covariance in the first n^2 entries.
    np.testing.assert_array_equal(runtime.covariances[2, :49], (np.eye(7) * 1e-3).ravel())
    np.testing.assert_array_equal(runtime.covariances[2, 49:], 0.0)
    # Recorded covariance: after the 3 augmented columns, 81 wide.
    assert table.record_layout() == (96 + 3, 81)
    assert EstimatorTable().record_layout() == (7, 36)


def test_table_rejects_two_augmented_layouts() -> None:
    estimator, sensors = _augmented()
    table = EstimatorTable(sensors=sensors)
    table.register(estimator)
    other = AugmentedAttitudeMEKF(
        IDENTITY, np.zeros(3), np.eye(12) * 1e-3, 1e-8,
        estimate_residual_dipole=True, residual_dipole_psd=1e-12,
    )
    with pytest.raises(ValueError, match="share one augmented layout"):
        table.register(other)


def test_switch_rules() -> None:
    estimator, sensors = _augmented()
    table = EstimatorTable(sensors=sensors)
    mekf = AttitudeMEKF(Q_HAT, W_HAT, _spd(6, 6, 1e-3), 1e-8)
    ekf = AttitudeEKF(IDENTITY, np.zeros(3), np.eye(7) * 1e-2, 1e-8)
    i_mekf, i_ekf, i_aug = (table.register(e) for e in (mekf, ekf, estimator))
    runtime = table.to_runtime()
    live = table.allocate_live()
    work = new_estimator_work()

    # First load: the prior.
    assert switch_estimator(i_mekf, 0, False, work, runtime, live) == 1
    np.testing.assert_array_equal(live.q, Q_HAT)
    np.testing.assert_array_equal(live.p[:36], mekf.covariance.ravel())
    assert live_trace(runtime, live, work) == pytest.approx(np.trace(mekf.covariance))

    # Carry into the EKF: L P L^T at the carried quaternion.
    assert switch_estimator(i_ekf, 1, False, work, runtime, live) == 2
    lift = _lift(Q_HAT)
    np.testing.assert_allclose(
        live.p[:49].reshape(7, 7), lift @ mekf.covariance @ lift.T, rtol=1e-6, atol=1e-12
    )
    np.testing.assert_allclose(live.q, Q_HAT, atol=1e-15)

    # Same row, same mode: nothing happens.
    before = live.p.copy()
    switch_estimator(i_ekf, 1, False, work, runtime, live)
    np.testing.assert_array_equal(live.p, before)

    # Into the augmented filter: the bias block starts at its prior.
    assert switch_estimator(i_aug, 2, False, work, runtime, live) == 6
    p9 = live.p[:81].reshape(9, 9)
    np.testing.assert_allclose(p9[:6, :6], mekf.covariance, rtol=1e-6, atol=1e-12)
    np.testing.assert_array_equal(p9[6:, 6:], estimator.covariance[6:, 6:])
    np.testing.assert_array_equal(live.aug[:3], estimator.initial_sensor_bias)

    # A reset on a mode change takes the prior, even for the same row.
    live.q[:] = IDENTITY
    switch_estimator(i_aug, 3, True, work, runtime, live)
    np.testing.assert_array_equal(live.p[:81], estimator.covariance.ravel())
    np.testing.assert_array_equal(live.q, estimator.quaternion)

    # A mode without an estimator holds the attitude and rate; the next
    # estimator starts from them with its prior covariance.
    live.q[:] = _exp(np.array([0.2, 0.1, -0.4]))
    live.w[:] = [1e-3, 2e-3, -3e-3]
    held_q, held_w = live.q.copy(), live.w.copy()
    assert switch_estimator(0, 4, False, work, runtime, live) == 0
    assert np.isnan(live_trace(runtime, live, work))
    switch_estimator(i_mekf, 5, False, work, runtime, live)
    np.testing.assert_array_equal(live.q, held_q)
    np.testing.assert_array_equal(live.w, held_w)
    np.testing.assert_array_equal(live.p[:36], mekf.covariance.ravel())


def test_idle_to_ekf_keeps_the_tangent_prior_at_the_held_mean() -> None:
    # The source supplies only the means. The target supplies an anisotropic
    # prior with attitude-rate cross terms, lifted at a different quaternion.
    prior_q = _exp(np.array([-0.8, 0.4, 0.2]))
    tangent = _spd(6, 25, 1e-3)
    prior_lift = _lift(prior_q)
    prior = prior_lift @ tangent @ prior_lift.T
    table = EstimatorTable()
    source = table.register(AttitudeMEKF(Q_HAT, W_HAT, np.eye(6) * 1e-5, 1e-8))
    target = table.register(AttitudeEKF(prior_q, np.zeros(3), prior, 1e-8))
    runtime = table.to_runtime()
    live = table.allocate_live()
    work = new_estimator_work()
    switch_estimator(source, 0, False, work, runtime, live)
    switch_estimator(0, 1, False, work, runtime, live)
    switch_estimator(target, 2, False, work, runtime, live)
    np.testing.assert_allclose(live.q, Q_HAT, atol=1e-15, rtol=0.0)
    np.testing.assert_array_equal(live.w, W_HAT)
    lift = _lift(Q_HAT)
    expected = lift @ tangent @ lift.T
    np.testing.assert_allclose(live.p[:49].reshape(7, 7), expected, atol=1e-12, rtol=1e-8)


def test_no_estimator_first_then_an_estimator_takes_its_prior() -> None:
    table = EstimatorTable()
    mekf = AttitudeMEKF(Q_HAT, W_HAT, _spd(6, 6, 1e-3), 1e-8)
    i_mekf = table.register(mekf)
    runtime = table.to_runtime()
    live = table.allocate_live()
    work = new_estimator_work()
    assert switch_estimator(0, 0, True, work, runtime, live) == 0
    switch_estimator(i_mekf, 1, False, work, runtime, live)
    np.testing.assert_array_equal(live.q, Q_HAT)
    np.testing.assert_array_equal(live.w, W_HAT)
    np.testing.assert_array_equal(live.p[:36], mekf.covariance.ravel())


def _quest_table():
    table = EstimatorTable()
    prior = _spd(6, 7, 1e-3)
    mekf = AttitudeMEKF(IDENTITY, np.zeros(3), prior, 1e-8)
    i_quest, i_mekf = table.register(AttitudeQUEST()), table.register(mekf)
    runtime = table.to_runtime()
    live = table.allocate_live()
    work = new_estimator_work()
    assert switch_estimator(i_quest, 0, True, work, runtime, live) == 9
    live.q[:] = Q_HAT
    live.w[:] = W_HAT
    work[GYRO_VALID] = 1  # This fixture supplies a fresh W_HAT.
    return i_quest, i_mekf, prior, runtime, live, work


@pytest.mark.parametrize("via_disabled", [True, False])
def test_missing_determination_rate_uses_filter_prior(via_disabled: bool) -> None:
    _, i_mekf, prior, runtime, live, work = _quest_table()
    # A held nonzero rate must not enter the filter as a fresh measurement.
    work[GYRO_VALID] = 0
    if via_disabled:
        switch_estimator(0, 1, False, work, runtime, live)
    switch_estimator(i_mekf, 2, False, work, runtime, live)
    np.testing.assert_array_equal(live.q, Q_HAT)
    np.testing.assert_array_equal(live.w, np.zeros(3))
    np.testing.assert_array_equal(live.p[:36].reshape(6, 6)[3:, 3:], prior[3:, 3:])


def test_quest_to_mekf_carries_the_attitude_block_only() -> None:
    # A QUEST tick with a solution: its attitude block is the determination
    # covariance; its rate block is a zero placeholder, not a covariance.
    i_quest, i_mekf, prior, runtime, live, work = _quest_table()
    attitude = _spd(3, 8, 1e-2)
    quest_p = np.zeros((6, 6))
    quest_p[:3, :3] = attitude
    live.p[:36] = quest_p.ravel()
    assert switch_estimator(i_mekf, 1, False, work, runtime, live) == 1
    expected = np.zeros((6, 6))
    expected[:3, :3] = attitude
    expected[3:, 3:] = prior[3:, 3:]
    np.testing.assert_array_equal(live.p[:36].reshape(6, 6), expected)
    np.testing.assert_array_equal(live.q, Q_HAT)
    np.testing.assert_array_equal(live.w, W_HAT)


def test_quest_without_a_solution_leaves_the_mekf_prior() -> None:
    i_quest, i_mekf, prior, runtime, live, work = _quest_table()
    quest_p = np.zeros((6, 6))
    quest_p[:3, :3] = np.nan
    live.p[:36] = quest_p.ravel()
    switch_estimator(i_mekf, 1, False, work, runtime, live)
    # Neither block carries, so the whole prior stays. The held attitude and
    # rate still carry.
    np.testing.assert_array_equal(live.p[:36].reshape(6, 6), prior)
    np.testing.assert_array_equal(live.q, Q_HAT)
    np.testing.assert_array_equal(live.w, W_HAT)


def test_mekf_to_quest_takes_the_attitude_and_rate_only() -> None:
    i_quest, i_mekf, prior, runtime, live, work = _quest_table()
    switch_estimator(i_mekf, 1, True, work, runtime, live)
    live.q[:] = Q_HAT
    live.w[:] = W_HAT
    assert switch_estimator(i_quest, 2, False, work, runtime, live) == 9
    np.testing.assert_array_equal(live.p[:36], 0.0)
    np.testing.assert_array_equal(live.q, Q_HAT)
    np.testing.assert_array_equal(live.w, W_HAT)


def test_simulate_switches_on_the_mode_tick_and_records_each_size() -> None:
    from GenADCS.backends.python.config import DynamicsConfig
    from GenADCS.backends.python.environment import DE421, Earth, Environment, IGRF14
    from GenADCS.backends.python.hardware import Satellite, SatelliteGeometry
    from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
    from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
        ADCSMode,
        ADCSStateMachine,
    )
    from GenADCS.backends.python.propagation import CoupledRK4Propagator
    from GenADCS.backends.python.simulate import ResultsFormat, simulate
    from GenADCS.backends.python.solver import CoupledSolver
    from GenADCS.backends.python.state import AttitudeState, OrbitalState, State

    estimator, sensors = _augmented()
    mekf = AttitudeMEKF(Q_HAT, np.zeros(3), np.eye(6) * 1e-3, 1e-10)
    ekf = AttitudeEKF(IDENTITY, np.zeros(3), np.eye(7) * 1e-3, 1e-10)
    machine = ADCSStateMachine(
        initial="a",
        modes=[
            ADCSMode(name="a", estimator=mekf),
            ADCSMode(name="b", estimator=ekf),
            ADCSMode(name="c", estimator=estimator),
            ADCSMode(name="d", estimator=ekf, reset_estimator=True),
        ],
        timeline=[(3.0, "b"), (5.0, "c"), (7.0, "d")],
    )
    satellite = Satellite(
        SatelliteGeometry(4.0, np.diag([0.035, 0.035, 0.008]), []),
        ADCSSubsystem(sensors=sensors, state_machine=machine),
    )
    radius = 6_878_137.0
    state = State(
        AttitudeState(Q_HAT, (0.0, 0.0, 0.0)),
        OrbitalState.from_cartesian((radius, 0.0, 0.0), (0.0, 7612.0, 0.0), 2_461_000.5),
    )
    fields = (
        simulate(
            satellite,
            Environment(planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421()),
            DynamicsConfig(forces=[], torques=[]),
            state,
            CoupledSolver(CoupledRK4Propagator(1.0), tf=9.0),
            resultsformat=ResultsFormat(
                N=1,
                estimated_attitude=True,
                estimated_covariance=True,
                estimated_sensor_biases=True,
                adcs_mode=True,
            ),
            seed=1,
            onboard_inputs=OnboardInputs(orbit="ideal"),
        )
        .satellites["sat_000"]
        .fields
    )
    modes = fields["adcs_mode"][:, 0].astype(int)
    np.testing.assert_array_equal(modes, [0, 0, 0, 1, 1, 2, 2, 3, 3, 3])
    covariance = fields["estimated_covariance"]
    assert covariance.shape == (10, 81)
    for row, mode in enumerate(modes):
        n = (6, 7, 9, 7)[mode]
        assert np.all(np.isfinite(covariance[row, : n * n]))
        assert np.all(np.isnan(covariance[row, n * n :]))
        assert np.all(np.isfinite(fields["estimated_sensor_biases"][row]) == (mode == 2))
    # Mode "d" resets the EKF to its prior on its first tick (one update from
    # the identity), while "b" carried the MEKF's attitude near Q_HAT.
    angle = lambda q: 2.0 * np.arccos(min(1.0, abs(float(np.dot(q, Q_HAT)))))
    assert angle(fields["estimated_attitude"][3]) < 0.05
    assert angle(fields["estimated_attitude"][7]) > 0.5
