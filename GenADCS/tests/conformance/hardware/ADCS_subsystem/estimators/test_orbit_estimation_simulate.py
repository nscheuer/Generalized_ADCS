"""Conformance: orbit estimators run through simulate() on every backend.

The satellite is built from the public Python API and handed to
``simulate(backend=...)``. Expectations come from each run's own GNSS readings
and truth, and from closed forms, never from another backend:

* the pass-through estimate equals the GNSS reading and its covariance equals
  the sensor noise;
* with ``orbit="ideal"`` the attitude estimates equal, bit for bit,
  those of the same run without an orbit estimator. With the default
  ``orbit="estimated"`` they change;
* the orbit EKF error stays within 5 sigma of its own covariance;
* the controller's goal uses the estimated orbit: the nadir boresight it is
  driven to points along minus the GNSS position, not minus the true one.
"""

import numpy as np
import pytest

from GenADCS import (
    DE421,
    IGRF14,
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    KeplerianOrbitalPropagator,
    OnboardInputs,
    OrbitalSolver,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
    Mode,
    OBCStateMachine,
    OBCSubsystem,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    AttitudeMEKF,
    OrbitEKF,
    OrbitGNSS,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NadirGoal, QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    GNSS,
    FineEarthSensor,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.python.state import WheelMomentumState

# Some runs here end between recorded rows. The tf-grid warning itself is
# tested in tests/conformance/propagation/test_tf_record_grid_warning.py.
pytestmark = pytest.mark.filterwarnings("ignore:Solver tf = .* recording interval:UserWarning")

BACKENDS = ("Python", "C", "Rust")
IDS = ("python", "cpp", "rust")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
R0 = np.array([6_878_137.0, 0.0, 0.0])
V0 = np.array([0.0, 5_383.0, 5_383.0])
JD0 = 2_461_000.5
DT, EVERY, TF = 1.0, 10, 200.0
ROWS = int(TF / (DT * EVERY)) + 1
GNSS_NOISE = np.diag([100.0**2] * 3 + [0.1**2] * 3)
ALL_FIELDS = ("estimated_position", "estimated_velocity", "estimated_orbit_covariance")


def _state() -> State:
    return State(
        AttitudeState(IDENTITY, np.array([0.001, -0.0005, 0.0008])),
        OrbitalState.from_cartesian(tuple(R0), tuple(V0), JD0),
    )


def _environment() -> Environment:
    return Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())


def _run(backend, orbit_estimator, use_estimated=True, gnss_noise=GNSS_NOISE):
    sensors = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-10, np.zeros(3)),
        Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1e-3, np.eye(3) * 1e-16, np.zeros(3)),
        GNSS(gnss_noise, np.zeros(6)),
    ]
    adcs = ADCSSubsystem(
        sensors=sensors,
        estimator=AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-3, 1e-12),
        N=EVERY,
        orbit_estimator=orbit_estimator,
    )
    result = simulate(
        Satellite(SatelliteGeometry(10.0, np.diag([0.1, 0.1, 0.1]), []), adcs),
        _environment(),
        DynamicsConfig(forces=[], torques=[]),
        _state(),
        CoupledSolver(CoupledRK4Propagator(dt=DT), tf=TF, progress=False),
        onboard_inputs=OnboardInputs(
            orbit="estimated" if use_estimated and orbit_estimator is not None else "ideal"
        ),
        backend=backend,
        resultsformat=ResultsFormat(
            N=EVERY,
            estimated_attitude=True,
            satellite_position=True,
            satellite_velocity=True,
            gnss_reading=True,
        ),
        seed=4,
    )
    return next(iter(result.satellites.values())).fields


@pytest.mark.parametrize("backend", BACKENDS, ids=IDS)
def test_pass_through_records_the_reading_and_sensor_noise(backend: str) -> None:
    fields = _run(backend, OrbitGNSS(record=ALL_FIELDS))
    assert fields["estimated_position"].shape == (ROWS, 3)
    assert fields["estimated_velocity"].shape == (ROWS, 3)
    assert fields["estimated_orbit_covariance"].shape == (ROWS, 36)
    np.testing.assert_array_equal(fields["estimated_position"], fields["gnss_reading"][:, :3])
    np.testing.assert_array_equal(fields["estimated_velocity"], fields["gnss_reading"][:, 3:])
    np.testing.assert_allclose(
        fields["estimated_orbit_covariance"],
        np.tile(GNSS_NOISE.ravel(), (ROWS, 1)),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("backend", BACKENDS, ids=IDS)
def test_truth_option_reproduces_the_run_without_an_orbit_estimator(backend: str) -> None:
    def ekf():
        return OrbitEKF(R0 + 300.0, V0 + 0.3, np.diag([1e6] * 3 + [1.0] * 3), np.zeros((6, 6)), gravity_degree=0)

    baseline = _run(backend, None)["estimated_attitude"]
    truth_orbit = _run(backend, ekf(), use_estimated=False)["estimated_attitude"]
    estimated_orbit = _run(backend, ekf(), use_estimated=True)["estimated_attitude"]
    np.testing.assert_array_equal(truth_orbit, baseline)
    assert not np.array_equal(estimated_orbit, baseline)


@pytest.mark.parametrize("backend", BACKENDS, ids=IDS)
def test_orbit_ekf_error_is_within_five_sigma(backend: str) -> None:
    # The truth here is point-mass gravity, so the filter uses gravity_degree=0.
    p0 = np.diag([1e3**2] * 3 + [1.0] * 3)
    estimator = OrbitEKF(
        R0 + np.array([800.0, -500.0, 300.0]),
        V0 + np.array([0.5, -0.4, 0.2]),
        p0,
        np.zeros((6, 6)),
        gravity_degree=0,
        record=ALL_FIELDS,
    )
    fields = _run(backend, estimator)
    error = np.hstack(
        (
            fields["estimated_position"] - fields["satellite_position"],
            fields["estimated_velocity"] - fields["satellite_velocity"],
        )
    )
    sigma = np.sqrt(fields["estimated_orbit_covariance"][:, ::7])
    assert np.all(np.isfinite(error))
    assert np.all(np.abs(error) <= 5.0 * sigma)
    assert np.linalg.norm(error[-1, :3]) < np.linalg.norm([800.0, -500.0, 300.0])


@pytest.mark.parametrize("backend", BACKENDS, ids=IDS)
def test_controller_goal_uses_the_estimated_orbit(backend: str) -> None:
    # 100 km GNSS position noise moves the estimated nadir by about 0.8 deg.
    noise = np.diag([1.0e5**2] * 3 + [1.0**2] * 3)
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), axis, 1e-3, 0.05, 0.5)
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ]
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=np.eye(3) * 0.05, kd=np.eye(3) * 0.08),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    machine = ADCSStateMachine(
        modes=(ADCSMode(name="point", goal=NadirGoal(), controller=controller),),
        initial="point",
    )

    def run(use_estimated: bool):
        adcs = ADCSSubsystem(
            sensors=[GNSS(noise, np.zeros(6))],
            reaction_wheels=wheels,
            N=EVERY,
            state_machine=machine,
            orbit_estimator=OrbitGNSS(),
        )
        state = State(
            AttitudeState(IDENTITY, np.zeros(3)),
            OrbitalState.from_cartesian(tuple(R0), tuple(V0), JD0),
            internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
        )
        result = simulate(
            Satellite(SatelliteGeometry(10.0, np.diag([0.1, 0.1, 0.1]), []), adcs),
            _environment(),
            DynamicsConfig(forces=[], torques=[]),
            state,
            CoupledSolver(CoupledRK4Propagator(dt=DT), tf=2.0 * EVERY * DT, progress=False),
            onboard_inputs=OnboardInputs(
                attitude="ideal",
                angular_rate="ideal",
                orbit="estimated" if use_estimated else "ideal",
                wheel_momentum="ideal",
            ),
            backend=backend,
            resultsformat=ResultsFormat(
                N=EVERY, feedforward_attitude=True, gnss_reading=True, satellite_position=True
            ),
            seed=7,
        )
        return next(iter(result.satellites.values())).fields

    def boresight(q: np.ndarray) -> np.ndarray:
        return quaternion_to_dcm(np.ascontiguousarray(q)).T @ np.array([0.0, 0.0, 1.0])

    estimated = run(True)
    truth = run(False)
    reading = estimated["gnss_reading"][0, :3]
    true_position = estimated["satellite_position"][0]
    np.testing.assert_allclose(
        boresight(estimated["feedforward_attitude"][0]), -reading / np.linalg.norm(reading), atol=1e-9
    )
    np.testing.assert_allclose(
        boresight(truth["feedforward_attitude"][0]),
        -true_position / np.linalg.norm(true_position),
        atol=1e-9,
    )
    angle = np.degrees(
        np.arccos(np.clip(np.dot(reading, true_position) / np.linalg.norm(reading) / np.linalg.norm(true_position), -1, 1))
    )
    assert angle > 0.1


@pytest.mark.parametrize("backend", BACKENDS, ids=IDS)
@pytest.mark.parametrize("mixed", [False, True], ids=["both", "one"])
def test_constellation_orbit_fields_follow_each_receiver(backend: str, mixed: bool) -> None:
    """Per-estimator requests stay local. Explicit fields apply to every member."""
    members = []
    for i, every in enumerate((2, 3)):
        estimator = None if mixed and i else OrbitGNSS(record=("estimated_position",))
        adcs = ADCSSubsystem(
            N=every,
            sensors=[GNSS(GNSS_NOISE, np.zeros(6))],
            orbit_estimator=estimator,
        )
        members.append(Satellite(SatelliteGeometry(10.0, np.eye(3), []), adcs))
    result = simulate_constellation(
        members,
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        [_state(), _state()],
        CoupledSolver(CoupledRK4Propagator(dt=0.25), tf=1.625, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(
            N=1,
            gnss_reading=True,
            estimated_velocity=not mixed,
            estimated_orbit_covariance=not mixed,
        ),
        seed=7,
    )
    for i, every in enumerate((2, 3)):
        member = result.satellites[f"sat_{i:03d}"]
        np.testing.assert_array_equal(member.times_s, np.arange(7) * 0.25)
        fields = member.fields
        if mixed and i:
            assert not set(ALL_FIELDS).intersection(fields)
            continue
        reading = fields["gnss_reading"]
        ticks = np.arange(7) % every == 0
        assert np.isfinite(reading[ticks]).all()
        assert np.isnan(reading[~ticks]).all()
        np.testing.assert_array_equal(fields["estimated_position"], reading[:, :3])
        if not mixed:
            np.testing.assert_array_equal(fields["estimated_velocity"], reading[:, 3:])
            covariance = fields["estimated_orbit_covariance"]
            assert np.isnan(covariance[~ticks]).all()
            np.testing.assert_allclose(
                covariance[ticks], np.tile(GNSS_NOISE.ravel(), (ticks.sum(), 1))
            )


@pytest.mark.parametrize("backend", BACKENDS, ids=IDS)
@pytest.mark.parametrize("use_estimated", [True, False])
@pytest.mark.parametrize("constellation", [False, True], ids=["single", "constellation"])
def test_expected_earth_reading_uses_the_selected_orbit(
    backend: str, use_estimated: bool, constellation: bool
) -> None:
    # Earth is 0.020 rad off boresight, outside the 0.010 rad field of view.
    # A GNSS bias puts the estimated Earth direction on boresight instead.
    adcs = ADCSSubsystem(
        N=2,
        sensors=[
            GNSS(GNSS_NOISE, np.array([-140_000.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
            FineEarthSensor(
                np.zeros(3), IDENTITY, IDENTITY, 1e-6 * np.eye(2), np.zeros(2), np.full(2, 0.01)
            ),
        ],
        estimator=AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-8, 0.0),
        orbit_estimator=OrbitGNSS(record=("estimated_orbit_covariance",)),
    )
    state = State(
        AttitudeState(IDENTITY, np.zeros(3)),
        OrbitalState.from_cartesian((140_000.0, 0.0, -7e6), (0.0, 7_500.0, 0.0), JD0),
    )
    run = simulate_constellation if constellation else simulate
    result = run(
        Satellite(SatelliteGeometry(10.0, np.eye(3), []), adcs),
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        [state, state] if constellation else state,
        CoupledSolver(CoupledRK4Propagator(0.25), tf=1.125, progress=False),
        onboard_inputs=OnboardInputs(orbit="estimated" if use_estimated else "ideal"),
        backend=backend,
        seed=7,
        resultsformat=ResultsFormat(expected_reading_missing=True),
    )
    assert len(result.satellites) == (2 if constellation else 1)
    for satellite in result.satellites.values():
        fields = satellite.fields
        missing = fields["expected_reading_missing"]
        covariance = fields["estimated_orbit_covariance"]
        expected = [1, 2, 3] if use_estimated else [0, 0, 0]
        np.testing.assert_allclose(covariance[::2], np.tile(GNSS_NOISE.ravel(), (3, 1)))
        assert np.isnan(covariance[1::2]).all()
        np.testing.assert_array_equal(missing[::2, 0], expected)
        assert np.isnan(missing[1::2]).all()


def _navigation_run(backend: str, path: str, case: str):
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), axis, 1e-3, 0.05, 0.5)
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ]
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.05, kd=0.08),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    # The initial mode can coast without a fix. The pointing mode uses
    # whatever the receiver supplies on its own entry tick.
    coast = ADCSMode("coast", goal=NadirGoal(), sensors={"*": False})
    point = ADCSMode(
        "point",
        goal=QuaternionGoal(IDENTITY) if case in ("fixed", "bound_missing") else NadirGoal(),
        controller=controller,
        sensors={"*": case in ("acquire", "later_loss")},
    )
    start = "coast" if case in ("passive", "acquire", "late_missing") else "point"
    timeline: list[tuple[float, str]] = []
    if case in ("acquire", "late_missing"):
        timeline = [(0.25, "point")]
    modes = [coast, point]
    if case == "later_loss":
        modes.append(
            ADCSMode("lost", goal=NadirGoal(), controller=controller, sensors={"*": False})
        )
        timeline = [(0.25, "lost")]
    estimator = (
        OrbitEKF(np.roll(R0, 1), np.roll(V0, 1), np.eye(6), np.zeros((6, 6)))
        if case == "prior"
        else OrbitGNSS()
    )
    adcs = ADCSSubsystem(
        sensors=[GNSS(GNSS_NOISE, np.zeros(6))],
        reaction_wheels=wheels,
        state_machine=ADCSStateMachine(initial=start, modes=modes, timeline=timeline),
        orbit_estimator=estimator,
    )
    state = State(
        AttitudeState(IDENTITY, np.zeros(3)),
        OrbitalState.from_cartesian(tuple(R0), tuple(V0), JD0),
        WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    obc = None
    if case in ("bound_fixed", "bound_missing"):
        # A goal supplied by the OBC overrides the mode default in either direction.
        target = QuaternionGoal(IDENTITY) if case == "bound_fixed" else NadirGoal()
        obc = OBCSubsystem(
            state_machine=OBCStateMachine(
                initial="track",
                modes=[Mode("track", bindings={"adcs": ("point", target)})],
                transitions=[],
            )
        )
    sat = Satellite(SatelliteGeometry(10.0, 0.1 * np.eye(3)), adcs, obc=obc)
    solver: Solver | CoupledSolver
    if path == "split":
        solver = Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.25)),
            attitude=AttitudeSolver(RK4AttitudePropagator(0.25)),
            tf=0.5,
            progress=False,
        )
    else:
        prop = CoupledDOP853Propagator(0.25) if path == "dop853" else CoupledRK4Propagator(0.25)
        solver = CoupledSolver(prop, tf=0.5, progress=False)
    fields = ResultsFormat(
        feedforward_attitude=True,
        estimated_position=True,
        commanded_wheel_torque=True,
        goal_attitude=True,
    )
    inputs = OnboardInputs(
        attitude="ideal",
        angular_rate="ideal",
        orbit="ideal" if case == "ideal" else "estimated",
        wheel_momentum="ideal",
    )
    if path == "fleet":
        return simulate_constellation(
            sat,
            Environment(),
            DynamicsConfig(),
            [state, state],
            solver,
            onboard_inputs=inputs,
            backend=backend,
            resultsformat=fields,
        )
    return simulate(
        sat,
        Environment(),
        DynamicsConfig(),
        state,
        solver,
        backend=backend,
        resultsformat=fields,
        onboard_inputs=inputs,
    )


@pytest.mark.parametrize("backend", BACKENDS, ids=IDS)
@pytest.mark.parametrize("path", ["rk4", "dop853", "split", "fleet"])
@pytest.mark.parametrize("case", ["missing", "late_missing", "bound_missing"])
def test_orbit_goal_never_substitutes_truth(backend: str, path: str, case: str) -> None:
    with pytest.raises(ValueError, match="(?i)controller needs orbit") as error:
        _navigation_run(backend, path, case)
    if case == "late_missing":
        assert "0.25" in str(error.value)


@pytest.mark.parametrize("backend", BACKENDS, ids=IDS)
@pytest.mark.parametrize("path", ["rk4", "dop853", "split", "fleet"])
@pytest.mark.parametrize(
    "case", ["prior", "ideal", "passive", "fixed", "bound_fixed", "acquire", "later_loss"]
)
def test_orbit_required_only_for_active_pointing(backend: str, path: str, case: str) -> None:
    for sat in _navigation_run(backend, path, case).satellites.values():
        fields = sat.fields
        position = fields["estimated_position"]
        if case == "passive":
            assert np.isnan(position).all()
            assert np.isfinite(fields["goal_attitude"]).all()
            np.testing.assert_array_equal(fields["commanded_wheel_torque"], 0.0)
            continue
        row = int(case in ("acquire", "later_loss"))
        q = fields["feedforward_attitude"][row]
        if case in ("fixed", "bound_fixed"):
            assert np.isnan(position).all()
            np.testing.assert_allclose(q, IDENTITY, atol=1e-12)
            continue
        if case == "prior":
            reference = np.roll(R0, 1)
        elif case == "ideal":
            assert np.isnan(position).all()
            reference = R0
        else:
            if case == "acquire":
                assert np.isnan(position[0]).all()
            else:
                np.testing.assert_array_equal(position[1], position[0])
            reference = position[row]
        axis = quaternion_to_dcm(np.ascontiguousarray(q)).T @ np.array([0.0, 0.0, 1.0])
        np.testing.assert_allclose(axis, -reference / np.linalg.norm(reference), atol=1e-10)
