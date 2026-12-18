"""OBC events at t=0 and at a switch tick reach the ADCS on the same tick.

Every backend and solver runs one order on each tick, t=0 included: the OBC
steps and applies its masks, then the ADCS state machine takes the OBC's
command and applies its mode masks, then the sensors are sampled and the
controller runs. The expected values follow from that order and are written
out here, not taken from another backend:

- An FDIR rate monitor that trips at t=0 puts the OBC in ``safe_mode``, whose
  binding puts the ADCS in ``detumble`` at t=0. ``detumble`` enables the
  magnetorquers that the initial mode masks off, and its B-cross law
  ``m = k (w x B) / |B|^2`` commands a dipole at t=0 from the t=0 readings.
- A timeline telecommand at t=0 moves the OBC from ``x`` to ``y``, so the ADCS
  is in mode ``b`` (index 1) from row 0, and the magnetometer that ``y`` masks
  off gives no reading at t=0.
- The same telecommand at t=1 s masks the magnetometer from the t=1 s sample
  on; the sample before it is finite.
- When the ADCS mode switches the magnetometer back on, its mask comes after
  the OBC's and wins, at t=0 and on a later switch tick: every sample is finite.
- OBC estimate conditions at t=0 see the initial estimate, before the t=0
  update: an identity estimate gives zero attitude control error although the
  truth is 90 deg away, and the covariance trace is that of the initial P (the
  full augmented P for an augmented filter). On later ticks the OBC sees the
  posterior from the tick before, again with the full augmented trace.
- The OBC takes at most one transition per tick, so a chain ``x -> y -> z``
  whose triggers both hold from the start is in ``y`` at t=0 and ``z`` one tick
  later. DOP853 used to step the state machines twice at t=0.
"""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
    KeplerianOrbitalPropagator,
    Magnetorquer,
    OrbitalSolver,
    OnboardInputs,
    OrbitalState,
    RK4AttitudePropagator,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AngularRateMonitor,
    BCross,
    FDIR,
    Mode,
    NoController,
    OBCStateMachine,
    OBCSubsystem,
    Telecommand,
    Transition,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
    AttitudeMEKF,
    AugmentedAttitudeMEKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer
from GenADCS.backends.python.hardware.OBC_subsystem import (
    ACEAbove,
    ACEBelow,
    CovarianceAbove,
    CovarianceBelow,
    RateAbove,
    RateErrorBelow,
)

BACKENDS = ("Python", "C", "Rust")
PATHS = ("coupled_rk4", "coupled_dop853", "split")
DT = 0.25
TF = 2.0
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
RATE = np.array([0.03, -0.04, 0.12])  # 13 times the FDIR limit below
RADIUS = 6_878_137.0
GAIN = 1.0e-4  # |m| about 0.25 A m^2 here: below the 1 A m^2 limit
P0 = 1.0e-4 * np.eye(6)  # MEKF initial covariance: trace 6e-4
MAX_DIPOLE = 1.0


def _solver(path: str):
    if path == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt=DT)),
            tf=TF,
            progress=False,
        )
    if path == "coupled_dop853":
        propagator = CoupledDOP853Propagator(dt=DT, rtol=1e-11, atol=1e-13)
    else:
        propagator = CoupledRK4Propagator(dt=DT)
    return CoupledSolver(propagator, tf=TF, progress=False)


def _sensors(gyro_noise: float = 1e-30, magnetometer_noise: float = 1e-30):
    common = dict(
        position=np.zeros(3), orientation=IDENTITY, misalignment=IDENTITY, bias=np.zeros(3)
    )
    return [
        Gyroscope(saturation_value=10.0, noise=gyro_noise * np.eye(3), **common),
        Magnetometer(saturation_value=1.0, noise=magnetometer_noise * np.eye(3), **common),
    ]


def _run(
    backend: str,
    path: str,
    adcs: ADCSSubsystem,
    obc: OBCSubsystem,
    orientation=IDENTITY,
    rate=RATE,
    covariance: bool = False,
):
    environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    speed = float(np.sqrt(environment.planetary_body.gravitational_parameter / RADIUS))
    state = State(
        attitude=AttitudeState(orientation=tuple(orientation), rates=tuple(rate)),
        orbit=OrbitalState.from_cartesian(
            position=(RADIUS, 0.0, 0.0),
            velocity=(0.0, 0.6 * speed, 0.8 * speed),
            julian_date=2_461_000.5,
        ),
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=10.0, inertia=0.1 * np.eye(3), panels=[]),
        adcs=adcs,
        obc=obc,
    )
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(path),
        backend=backend,
        onboard_inputs=(
            OnboardInputs(orbit="ideal")
            if adcs.estimator is not None
            else OnboardInputs(angular_rate="ideal")
        ),
        resultsformat=ResultsFormat(
            N=1,
            obc_mode=True,
            adcs_mode=True,
            commanded_magnetic_dipole=True,
            magnetometer_reading=True,
            estimated_covariance=covariance,
        ),
    )
    sat = result.satellites["sat_000"]
    rows = len(sat.times_s)
    assert rows == int(TF / DT) + 1
    field = np.asarray(sat.magnetometer_reading, dtype=np.float64).reshape(rows, -1)[:, :3]
    out = (
        np.asarray(sat.obc_mode, dtype=np.float64)[:, 0],
        np.asarray(sat.adcs_mode, dtype=np.float64)[:, 0],
        np.asarray(sat.commanded_magnetic_dipole, dtype=np.float64),
        field,
    )
    if covariance:
        out += (np.asarray(sat.estimated_covariance, dtype=np.float64),)
    return out


def _telecommand_case(t_go: float, b_sensors: dict | None = None):
    adcs = ADCSSubsystem(
        sensors=_sensors(),
        N=1,
        state_machine=ADCSStateMachine(
            initial="a", modes=[ADCSMode("a"), ADCSMode("b", sensors=b_sensors or {})]
        ),
    )
    obc = OBCSubsystem(
        N=1,
        state_machine=OBCStateMachine(
            initial="x",
            modes=[
                Mode("x", bindings={"adcs": "a"}),
                Mode("y", bindings={"adcs": "b", "sensors": {"Magnetometer": False}}),
            ],
            transitions=[Transition("x", "y", Telecommand("GO"))],
        ),
        timeline=[(t_go, "GO")],
    )
    return adcs, obc


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_fdir_trip_at_t0_commands_the_safe_mode_at_t0(backend: str, path: str) -> None:
    adcs = ADCSSubsystem(
        magnetorquers=[
            Magnetorquer((0.0, 0.0, 0.0), tuple(axis), MAX_DIPOLE) for axis in np.eye(3)
        ],
        sensors=_sensors(),
        N=1,
        state_machine=ADCSStateMachine(
            initial="point",
            modes=[
                ADCSMode("point", controller=NoController(), actuators={"Magnetorquer": False}),
                ADCSMode("detumble", controller=BCross(gain=GAIN), actuators={"Magnetorquer": True}),
            ],
        ),
    )
    obc = OBCSubsystem(
        N=1,
        state_machine=OBCStateMachine(
            initial="nominal",
            modes=[
                Mode("nominal", bindings={"adcs": "point"}),
                Mode("safe_mode", bindings={"adcs": "detumble"}),
            ],
            transitions=[],
        ),
        fdir=FDIR([AngularRateMonitor(0.01)]),
    )
    obc_mode, adcs_mode, dipole, field = _run(backend, path, adcs, obc)

    assert obc_mode[0] == 1  # safe_mode
    assert adcs_mode[0] == 1  # detumble
    # B-cross on the t=0 readings; the gyro reads the initial rate.
    expected = GAIN * np.cross(RATE, field[0]) / np.dot(field[0], field[0])
    assert 0.1 < np.max(np.abs(expected)) < MAX_DIPOLE
    np.testing.assert_allclose(dipole[0], expected, rtol=1e-9, atol=1e-12)
    # The magnetorquers stay enabled: the command is nonzero on every tick.
    assert np.all(np.linalg.norm(dipole, axis=1) > 1e-2)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_timeline_telecommand_at_t0_binds_the_adcs_mode_and_masks_at_t0(
    backend: str, path: str
) -> None:
    obc_mode, adcs_mode, _, field = _run(backend, path, *_telecommand_case(0.0))

    np.testing.assert_array_equal(obc_mode, np.ones_like(obc_mode))
    np.testing.assert_array_equal(adcs_mode, np.ones_like(adcs_mode))
    assert np.all(np.isnan(field))


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_switch_tick_samples_with_the_new_masks(backend: str, path: str) -> None:
    obc_mode, adcs_mode, _, field = _run(backend, path, *_telecommand_case(1.0))

    switch = int(round(1.0 / DT))
    expected_mode = (np.arange(len(adcs_mode)) >= switch).astype(np.float64)
    np.testing.assert_array_equal(obc_mode, expected_mode)
    np.testing.assert_array_equal(adcs_mode, expected_mode)
    assert np.all(np.isfinite(field[:switch]))
    assert np.all(np.isnan(field[switch:]))


@pytest.mark.parametrize("t_go", (0.0, 1.0))
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_adcs_mode_masks_come_after_obc_masks(backend: str, path: str, t_go: float) -> None:
    case = _telecommand_case(t_go, b_sensors={"Magnetometer": True})
    _, adcs_mode, _, field = _run(backend, path, *case)

    assert adcs_mode[-1] == 1
    assert np.all(np.isfinite(field))


def _estimator():
    return AttitudeMEKF(IDENTITY, np.zeros(3), P0, 1e-8 * np.eye(3))


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_t0_attitude_error_condition_uses_the_initial_estimate(backend: str, path: str) -> None:
    goal = QuaternionGoal(IDENTITY)
    adcs = ADCSSubsystem(
        sensors=_sensors(),
        N=1,
        estimator=_estimator(),
        state_machine=ADCSStateMachine(
            initial="hold", modes=[ADCSMode("hold", goal=goal, controller=NoController())]
        ),
    )
    obc = OBCSubsystem(
        N=1,
        state_machine=OBCStateMachine(
            initial="init",
            modes=[Mode("init", bindings={"adcs": ("hold", goal)}), Mode("fine"), Mode("large")],
            transitions=[
                Transition("init", "large", ACEAbove(0.5), priority=10),
                Transition("init", "fine", ACEBelow(0.1), priority=5),
            ],
        ),
    )
    # Truth: 90 deg about x. The estimate starts at identity, the goal is
    # identity, so the error the OBC sees at t=0 is 0 rad -> "fine" (1). With
    # the true attitude it would be pi/2 rad -> "large" (2).
    truth = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])
    obc_mode, _, _, _ = _run(backend, path, adcs, obc, orientation=truth, rate=np.zeros(3))

    assert obc_mode[0] == 1
    np.testing.assert_array_equal(obc_mode, np.ones_like(obc_mode))


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_t0_covariance_condition_uses_the_initial_covariance(backend: str, path: str) -> None:
    trace_p0 = 6.0e-4  # trace of 1e-4 * I_6, before the t=0 measurement update
    adcs = ADCSSubsystem(
        sensors=_sensors(),
        N=1,
        estimator=_estimator(),
        state_machine=ADCSStateMachine(
            initial="hold", modes=[ADCSMode("hold", controller=NoController())]
        ),
    )
    obc = OBCSubsystem(
        N=1,
        state_machine=OBCStateMachine(
            initial="init",
            modes=[Mode("init"), Mode("at_p0")],
            transitions=[
                Transition(
                    "init",
                    "at_p0",
                    CovarianceAbove(trace_p0 * (1 - 1e-9)) & CovarianceBelow(trace_p0 * (1 + 1e-9)),
                )
            ],
        ),
    )
    obc_mode, _, _, _ = _run(backend, path, adcs, obc, rate=np.zeros(3))

    assert obc_mode[0] == 1


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_obc_uses_last_estimate_before_a_mode_switch(backend: str, path: str) -> None:
    # Truth spins at 0.13 rad/s, the initial estimates are all at rest.
    # The initial OBC binding selects a mode inheriting the subsystem prior.
    # The next two decisions use the last sampled attitude, covariance
    # and zero rate. Using truth at any tick would block the transition.
    goal = QuaternionGoal(IDENTITY)
    offset = np.array([np.cos(0.3), 0.0, 0.0, np.sin(0.3)])
    coarse = AttitudeMEKF(offset, np.zeros(3), 1e-2 * np.eye(6), 1e-12)
    fine = AttitudeMEKF(IDENTITY, np.zeros(3), 1e-6 * np.eye(6), 1e-12)
    adcs = ADCSSubsystem(
        sensors=_sensors(gyro_noise=1e-8, magnetometer_noise=1e-12),
        N=1,
        estimator=_estimator(),
        state_machine=ADCSStateMachine(
            initial="coarse",
            modes=[
                ADCSMode("coarse", goal=goal, estimator=coarse, sensors={"*": False}),
                ADCSMode("fine", goal=goal, estimator=fine, reset_estimator=True),
                ADCSMode("measure", goal=goal, estimator=fine, sensors={"*": True}),
                ADCSMode("startup", goal=goal, sensors={"*": False}),
            ],
        ),
    )
    rate = RateErrorBelow(0.1)
    obc = OBCSubsystem(
        N=1,
        state_machine=OBCStateMachine(
            initial="init",
            modes=[
                Mode("init", bindings={"adcs": "startup"}),
                Mode("coast", bindings={"adcs": "coarse"}),
                Mode("track", bindings={"adcs": "fine"}),
                Mode("read", bindings={"adcs": "measure"}),
            ],
            transitions=[
                Transition("init", "coast", rate & ACEBelow(0.1) & CovarianceBelow(1e-3)),
                Transition("coast", "track", rate & ACEAbove(0.5) & CovarianceAbove(1e-2)),
                Transition("track", "read", rate & ACEBelow(0.1) & CovarianceBelow(1e-4)),
            ],
        ),
    )
    obc_mode, adcs_mode, _, field, cov = _run(backend, path, adcs, obc, covariance=True)
    # Startup trace 6e-4, coarse trace 6e-2, fine trace (6 + 3 dt^2) 1e-6.
    np.testing.assert_array_equal(obc_mode[:3], [1, 2, 3])
    np.testing.assert_array_equal(adcs_mode[:3], [0, 1, 2])
    np.testing.assert_allclose(np.trace(cov[0].reshape(6, 6)), 6e-2, atol=1e-12)
    np.testing.assert_allclose(np.trace(cov[1].reshape(6, 6)), (6 + 3 * DT**2) * 1e-6, atol=1e-12)
    assert np.isnan(field[:2]).all()
    assert np.isfinite(field[2]).all()


def _covariance_case(estimator, trace_p0: float):
    adcs = ADCSSubsystem(
        sensors=_sensors(),
        N=1,
        estimator=estimator,
        state_machine=ADCSStateMachine(
            initial="hold", modes=[ADCSMode("hold", controller=NoController())]
        ),
    )
    obc = OBCSubsystem(
        N=1,
        state_machine=OBCStateMachine(
            initial="init",
            modes=[Mode("init"), Mode("at_p0")],
            transitions=[
                Transition(
                    "init",
                    "at_p0",
                    CovarianceAbove(trace_p0 * (1 - 1e-9)) & CovarianceBelow(trace_p0 * (1 + 1e-9)),
                )
            ],
        ),
    )
    return adcs, obc


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_t0_covariance_condition_uses_the_full_augmented_covariance(
    backend: str, path: str
) -> None:
    # External-torque augmentation: P0 = diag(1e-4 I_6, 1e-6 I_3). The OBC
    # sees the trace of the whole 9x9 P0, 6e-4 + 3e-6 = 6.03e-4, not 6e-4.
    trace_p0 = 6.03e-4
    p0 = np.diag([1.0e-4] * 6 + [1.0e-6] * 3)
    estimator = AugmentedAttitudeMEKF(
        IDENTITY,
        np.zeros(3),
        p0,
        1e-8 * np.eye(3),
        estimate_external_torque=True,
        external_torque_psd=1e-14,
    )
    obc_mode, _, _, _ = _run(
        backend, path, *_covariance_case(estimator, trace_p0), rate=np.zeros(3)
    )

    assert obc_mode[0] == 1


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_later_tick_covariance_condition_uses_the_full_augmented_covariance(
    backend: str, path: str
) -> None:
    # Same augmented MEKF as above, now with informative sensors, so the
    # condition is decided by an updated covariance on a later tick. On tick k
    # the OBC sees the posterior from tick k-1 (it steps before sampling).
    #
    # Tick 0 posterior. The gyro (noise 1e-10) pins the rate: about 1e-10 per
    # axis. The magnetometer (noise 1e-16) pins the two attitude axes normal
    # to the field but says nothing about rotation about it, which keeps its
    # prior 1e-4. The torque block has no cross-covariance at t=0, so no
    # measurement reaches it: it stays 3e-6. So
    #   6x6 block trace = 1e-4 + (field-normal axes, ~1.3e-6) + 3e-10 ~ 1.013e-4
    #   full trace      = 6x6 block + 3e-6                           ~ 1.043e-4
    # and the threshold 1.025e-4 sits between them: the full trace is at least
    # 1e-4 + 3e-6 = 1.03e-4 on hand-count alone. Tick 1 propagates with the
    # gyro rate and updates again; the field axis is now observable through
    # the motion and the trace drops to ~3.4e-5.
    #
    # Expected rows: tick 0 sees trace(P0) = 6.03e-4 (stay), tick 1 sees the
    # full tick-0 trace 1.043e-4 (stay; the 6x6 block 1.013e-4 would fire,
    # which is what Rust did before), tick 2 sees ~3.4e-5 (fire). So the
    # transition shows on row 2.
    threshold = 1.025e-4
    estimator = AugmentedAttitudeMEKF(
        IDENTITY,
        np.zeros(3),
        np.diag([1.0e-4] * 6 + [1.0e-6] * 3),
        1e-8 * np.eye(3),
        estimate_external_torque=True,
        external_torque_psd=1e-14,
    )
    adcs = ADCSSubsystem(
        sensors=_sensors(gyro_noise=1e-10, magnetometer_noise=1e-16),
        N=1,
        estimator=estimator,
        state_machine=ADCSStateMachine(
            initial="hold", modes=[ADCSMode("hold", controller=NoController())]
        ),
    )
    obc = OBCSubsystem(
        N=1,
        state_machine=OBCStateMachine(
            initial="init",
            modes=[Mode("init"), Mode("converged")],
            transitions=[Transition("init", "converged", CovarianceBelow(threshold))],
        ),
    )
    # Truth 0.2 rad from the identity estimate, slow tumble.
    truth = np.array([np.cos(0.1), 0.6 * np.sin(0.1), 0.8 * np.sin(0.1), 0.0])
    obc_mode, _, _, _, cov = _run(
        backend,
        path,
        adcs,
        obc,
        orientation=truth,
        rate=np.array([0.001, -0.002, 0.001]),
        covariance=True,
    )

    p = cov.reshape(len(cov), 9, 9)
    full = np.trace(p, axis1=1, axis2=2)
    block = np.trace(p[:, :6, :6], axis1=1, axis2=2)
    # The traces the bracket above relies on.
    np.testing.assert_allclose(full[0] - block[0], 3.0e-6, rtol=1e-6)
    assert block[0] < threshold < full[0]
    assert full[1] < threshold

    expected = np.ones(len(obc_mode))
    expected[:2] = 0.0
    np.testing.assert_array_equal(obc_mode, expected)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_two_transition_chain_takes_one_step_per_tick_from_t0(
    backend: str, path: str
) -> None:
    adcs = ADCSSubsystem(
        sensors=_sensors(),
        N=1,
        state_machine=ADCSStateMachine(
            initial="a", modes=[ADCSMode("a"), ADCSMode("b"), ADCSMode("c")]
        ),
    )
    obc = OBCSubsystem(
        N=1,
        state_machine=OBCStateMachine(
            initial="x",
            modes=[
                Mode("x", bindings={"adcs": "a"}),
                Mode("y", bindings={"adcs": "b"}),
                Mode("z", bindings={"adcs": "c"}),
            ],
            transitions=[
                Transition("x", "y", RateAbove(0.01)),
                Transition("y", "z", RateAbove(0.01)),
            ],
        ),
    )
    obc_mode, adcs_mode, _, _ = _run(backend, path, adcs, obc)

    # |RATE| = 0.13 rad/s > 0.01 throughout: x -> y at t=0, y -> z at t=DT.
    expected = np.full(len(obc_mode), 2.0)
    expected[0] = 1.0
    np.testing.assert_array_equal(obc_mode, expected)
    np.testing.assert_array_equal(adcs_mode, expected)
