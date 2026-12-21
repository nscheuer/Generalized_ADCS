"""Run features on a spacecraft that carries every sensor and actuator type.

Each test covers one feature and is parametrized by device, so a device that a
feature drops or mixes up fails under its own name. The runs are cached, so
adding a device costs no extra simulation.
"""

from dataclasses import replace
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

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
    Environment,
    KeplerianOrbitalPropagator,
    MonteCarloConfig,
    OnboardInputs,
    OrbitalSolver,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    WheelMomentumState,
    WheelSpeedSensor,
    simulate,
    simulate_constellation,
    simulate_mc,
)
from GenADCS.backends.python.hardware import (
    AttitudeController,
    HoganSchaubManagement,
    L2Allocator,
    Magnetorquer,
    Passthrough,
    QuaternionPD,
    ReactionWheel,
    Thruster,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import actuators
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import VectorGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    GNSS,
    Accelerometer,
    AutonomousStarTracker,
    CoarseSunSensor,
    FineEarthSensor,
    FineSunSensor,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSMode,
    ADCSStateMachine,
)
from GenADCS.backends.shared._runtime_spec import SENSOR_CLASSES
from GenADCS.backends.shared.simulationresult import SimulationResult

EPOCH = 2_461_000.5
POSITION = np.array([-7.0e6, 0.0, 0.0])  # on the sunlit side at EPOCH
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
MASS, THRUST = 4.0, 1e-3
SEED = 2**63 + 5
SEED_STRIDE = 0x9E3779B97F4A7C15  # between fleet members and between Monte Carlo runs
BACKENDS = ("Python", "C", "Rust")
# Each device and the recorded history that shows what it did.
OUTPUT = {
    "Gyroscope": "gyroscope_reading",
    "Magnetometer": "magnetometer_reading",
    "AutonomousStarTracker": "autonomous_star_tracker_reading",
    "CoarseSunSensor": "coarse_sun_sensor_reading",
    "FineSunSensor": "fine_sun_sensor_reading",
    "FineEarthSensor": "fine_earth_sensor_reading",
    "GNSS": "gnss_reading",
    "Accelerometer": "accelerometer_reading",
    "ReactionWheel": "reaction_wheel_torque",
    "Magnetorquer": "magnetorquer_torque",
    "Thruster": "thruster_torque",
}
SENSORS = tuple(name for name, field in OUTPUT.items() if field.endswith("_reading"))
Histories = dict[str, np.ndarray]


def _seed(slot: int) -> int:
    return (SEED + slot * SEED_STRIDE) % 2**64


def _facing(direction: np.ndarray) -> np.ndarray:
    """Mounting that turns a body direction to 0.2 rad from the sensor's z axis."""
    unit = direction / np.linalg.norm(direction)
    seen = np.array([0.0, np.sin(0.2), np.cos(0.2)])
    q = np.concatenate(([1.0 + unit @ seen], np.cross(unit, seen)))
    return q / np.linalg.norm(q)


def _satellite(off_device: str = "", off_mode: str = "") -> Satellite:
    """One of each device, with one class switched off on the device or by the mode."""
    at = np.zeros(3)
    sun = _facing(DE421().sun_position_eci(EPOCH) - POSITION)
    earth = _facing(-POSITION)
    sensors = [
        Gyroscope(at, IDENTITY, IDENTITY, 5.0, 1e-8 * np.eye(3), np.zeros(3)),
        Magnetometer(at, IDENTITY, IDENTITY, 1e-3, 1e-16 * np.eye(3), np.zeros(3)),
        AutonomousStarTracker(at, sun, IDENTITY, np.pi, 1e-8 * np.eye(3), np.zeros(3), 0.01),
        CoarseSunSensor(at, sun, IDENTITY, np.array([0.0, 0.0, 1.0]), 1.0, 2.0, 1e-6, 0.0, 1.5),
        FineSunSensor(at, sun, IDENTITY, 1e-8 * np.eye(2), np.zeros(2), np.ones(2)),
        FineEarthSensor(at, earth, IDENTITY, 1e-8 * np.eye(2), np.zeros(2), np.ones(2)),
        GNSS(np.diag([4.0] * 3 + [0.01] * 3), np.zeros(6)),
        Accelerometer(at, IDENTITY, IDENTITY, 60.0, 1e-8 * np.eye(3), np.zeros(3)),
    ]
    axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    origin = (0.0, 0.0, 0.0)
    wheels = [
        ReactionWheel(origin, axis, 1e-5, max_torque=1e-3, max_momentum=0.02) for axis in axes
    ]
    magnetorquers = [Magnetorquer(origin, axis, 0.2) for axis in axes]
    thrusters = [Thruster((0.1, 0.0, 0.0), (0.0, 1.0, 0.0), THRUST, 200.0, enabled=True)]
    for device in (*sensors, *wheels, *magnetorquers, *thrusters):
        if type(device).__name__ == off_device:
            device.enabled = False
    controller = AttitudeController(
        feedback=QuaternionPD(kp=0.002, kd=0.02),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
        desaturation=HoganSchaubManagement(gain=1e-3, mtq_gain=0.01),
    )
    mask: dict[object, bool] = {off_mode: False}
    mode = ADCSMode(
        "run",
        goal=VectorGoal((0.0, 1.0, 0.0)),
        controller=controller,
        sensors=mask if off_mode in SENSORS else {},
        actuators=mask if off_mode in OUTPUT and off_mode not in SENSORS else {},
    )
    return Satellite(
        SatelliteGeometry(MASS, np.diag([0.04, 0.05, 0.03])),
        ADCSSubsystem(
            reaction_wheels=wheels,
            magnetorquers=magnetorquers,
            thrusters=thrusters,
            sensors=sensors,
            state_machine=ADCSStateMachine(initial=mode.name, modes=[mode]),
        ),
    )


AnySolver = CoupledSolver | Solver
SOLVERS: dict[str, AnySolver] = {
    "rk4": CoupledSolver(CoupledRK4Propagator(0.5), tf=2.0, progress=False),
    "dop853": CoupledSolver(CoupledDOP853Propagator(0.5), tf=2.0, progress=False),
    "split": Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.5)),
        attitude=AttitudeSolver(RK4AttitudePropagator(0.5)),
        tf=2.0,
        progress=False,
        ignore_thruster_force=True,
    ),
}


def _inputs(
    satellite: Satellite, solver: str = "rk4"
) -> tuple[Satellite, Environment, DynamicsConfig, State, AnySolver]:
    return (
        satellite,
        Environment(magnetic_field=IGRF14(), ephemeris=DE421()),
        DynamicsConfig(forces=[], torques=[]),
        State(
            AttitudeState(IDENTITY, np.array([0.01, -0.02, 0.005])),
            OrbitalState.from_cartesian(POSITION, np.array([0.0, 5300.0, 5300.0]), EPOCH),
            WheelMomentumState(wheel_momentum=np.array([4e-3, -3e-3, 2e-3])),
        ),
        SOLVERS[solver],
    )


def _format() -> ResultsFormat:
    return ResultsFormat(N=1, **dict.fromkeys(OUTPUT.values(), True))


def _single(backend: str, satellite: Satellite, seed: int = SEED, solver: str = "rk4") -> Histories:
    result = simulate(
        *_inputs(satellite, solver),
        backend=backend,
        resultsformat=_format(),
        seed=seed,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )
    return result.satellites["sat_000"].fields


@cache
def _plain(backend: str, seed: int = SEED) -> Histories:
    return _single(backend, _satellite(), seed)


@cache
def _fleet(backend: str) -> SimulationResult:
    satellite, environment, dynamics, state, solver = _inputs(_satellite())
    return simulate_constellation(
        satellite,
        environment,
        dynamics,
        [state, state],
        solver,
        backend=backend,
        resultsformat=_format(),
        seed=SEED,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )


@cache
def _trials(backend: str) -> list[Histories]:
    result = simulate_mc(
        *_inputs(_satellite()),
        MonteCarloConfig(),
        n_runs=2,
        backend=backend,
        resultsformat=_format(),
        seed=SEED,
        max_workers=1,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )
    return [result[run].satellites["sat_000"].fields for run in range(2)]


@cache
def _rerun(backend: str) -> Histories:
    result = simulate(
        *_inputs(_satellite()),
        backend=backend,
        resultsformat=_format(),
        seed=SEED,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )
    with TemporaryDirectory() as folder:
        loaded = SimulationResult.load(result.save(Path(folder) / "run.h5"))
    return loaded.rerun().satellites["sat_000"].fields


@cache
def _other_solver(backend: str, solver: str) -> Histories:
    return _single(backend, _satellite(), solver=solver)


every_device = pytest.mark.parametrize("device", OUTPUT)
every_backend = pytest.mark.parametrize("backend", BACKENDS)


@every_backend
@every_device
def test_the_device_works(device: str, backend: str) -> None:
    """The other tests mean something only if each history is finite and nonzero."""
    history = _plain(backend)[OUTPUT[device]]
    assert np.isfinite(history).all()
    assert np.any(history != 0.0)


@pytest.mark.parametrize("backend", ("C", "Rust"))
@every_device
def test_backends_agree(device: str, backend: str) -> None:
    expected = _plain("Python")[OUTPUT[device]]
    scale = float(np.max(np.abs(expected)))
    np.testing.assert_allclose(_plain(backend)[OUTPUT[device]], expected, rtol=0, atol=1e-9 * scale)


@every_backend
@every_device
def test_constellation_members_match_single_runs(device: str, backend: str) -> None:
    for member in range(2):
        np.testing.assert_array_equal(
            _fleet(backend).satellites[f"sat_{member:03d}"].fields[OUTPUT[device]],
            _plain(backend, _seed(member))[OUTPUT[device]],
        )


@every_backend
@every_device
def test_monte_carlo_trials_match_single_runs(device: str, backend: str) -> None:
    for run, trial in enumerate(_trials(backend)):
        np.testing.assert_array_equal(
            trial[OUTPUT[device]], _plain(backend, _seed(run))[OUTPUT[device]]
        )


@cache
def _model_runs(backend: str) -> tuple[Histories, Histories]:
    """Use the same mismatched hardware as an onboard model and then as the plant."""
    model = _satellite()
    tilt = np.array([1.0, 0.01, -0.02, 0.04])
    sensors = list(model.adcs.sensors)
    for index, sensor in enumerate(sensors):
        if isinstance(sensor, GNSS):
            # GNSS has no mounting. Change its uncertainty instead.
            sensors[index] = GNSS(100.0 * np.eye(6), np.zeros(6))
        else:
            sensor.misalignment = tilt / np.linalg.norm(tilt)
    model.adcs.sensors = sensors
    for device in (*model.adcs.reaction_wheels, *model.adcs.magnetorquers):
        x, y, z = device.orientation
        device.orientation = (-x, -y, -z)
        if isinstance(device, ReactionWheel):
            device.max_torque = 1e-5
        else:
            device.max_dipole = 1e-3
    model.adcs.thrusters[0].thrust = 2 * THRUST
    result = simulate(
        *_inputs(_satellite()),
        model_satellite=model,
        backend=backend,
        resultsformat=_format(),
        seed=SEED,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )
    return result.satellites["sat_000"].fields, _single(backend, model)


@every_backend
@every_device
def test_model_satellite_keeps_the_physical_devices(device: str, backend: str) -> None:
    """At the first tick the two plants have identical states and noise draws."""
    field = OUTPUT[device]
    modeled, swapped = _model_runs(backend)
    actual = _plain(backend)[field][0]
    alternate = swapped[field][0]
    assert np.isfinite(alternate).all()
    assert not np.array_equal(actual, alternate)
    if device in SENSORS or device == "Thruster":
        # Calibration cannot alter a raw reading or the thrust of a scheduled burn.
        np.testing.assert_array_equal(modeled[field][0], actual)
    else:
        # Both controllers use the same smaller limits. Reversing only the
        # physical axes reverses the torque from the same device commands.
        assert np.any(alternate)
        assert not np.array_equal(modeled[field][0], actual)
        np.testing.assert_allclose(modeled[field][0], -alternate, rtol=1e-10, atol=1e-15)


@pytest.mark.parametrize("target", ["Python", "Rust"])
def test_native_cpp_device_replay(target: str, tmp_path: Path) -> None:
    """Exercise the containers that native C++ devices actually save to HDF5."""
    # A new device needs hardware and an observable history in this fixture.
    actuator_names = {
        name
        for name, cls in vars(actuators).items()
        if isinstance(cls, type) and cls.__module__.startswith(actuators.__name__ + ".")
    }
    assert set(OUTPUT) == set(SENSOR_CLASSES) | actuator_names
    satellite = _satellite()
    for wheel in satellite.adcs.reaction_wheels:
        wheel.speed_sensor = WheelSpeedSensor(noise=1e-6, bias=0.1)
    result = simulate(
        *_inputs(satellite),
        backend="C",
        resultsformat=replace(_format(), wheel_speed_reading=True),
        seed=SEED,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )
    # The first run uses the C++ solver with Python hardware. Rebuild the
    # hardware in C++ before saving so the file contains native field types.
    native = result.rerun(backend="C")
    loaded = SimulationResult.load(native.save(tmp_path / "devices.h5"))
    assert loaded.configuration is not None and loaded.configuration["object_backend"] == "C"
    replay = loaded.rerun(backend=target)
    assert replay.configuration is not None and replay.configuration["object_backend"] == target
    for field in (*OUTPUT.values(), "wheel_speed_reading"):
        expected = native.satellites["sat_000"].fields[field]
        actual = replay.satellites["sat_000"].fields[field]
        assert np.isfinite(expected).all() and np.any(expected), field
        scale = float(np.max(np.abs(expected)))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9 * scale, err_msg=field)


@every_backend
@every_device
def test_a_saved_run_repeats_the_device(device: str, backend: str) -> None:
    np.testing.assert_array_equal(_rerun(backend)[OUTPUT[device]], _plain(backend)[OUTPUT[device]])


@every_backend
@pytest.mark.parametrize("solver", ("dop853", "split"))
@every_device
def test_every_solver_drives_the_device(device: str, solver: str, backend: str) -> None:
    """Compare first samples with the same forces applied to the orbit."""
    other, fixed = _other_solver(backend, solver)[OUTPUT[device]], _plain(backend)[OUTPUT[device]]
    assert other.shape == fixed.shape
    if solver == "split" and device == "Accelerometer":
        # The Kepler orbit ignores thrust. Match its specific force and keep
        # the same sensor noise draw in the coupled reference.
        fixed = _single(backend, _satellite(off_device="Thruster"))[OUTPUT[device]]
    np.testing.assert_allclose(other[0], fixed[0], rtol=1e-9, atol=1e-15)


@every_backend
@pytest.mark.parametrize("solver", tuple(SOLVERS))
def test_accelerometer_senses_only_applied_thrust(solver: str, backend: str) -> None:
    """A paired run cancels sensor noise and isolates the applied thrust."""
    firing = _single(backend, _satellite(), solver=solver)["accelerometer_reading"]
    silent = _single(backend, _satellite(off_device="Thruster"), solver=solver)
    difference = firing[0] - silent["accelerometer_reading"][0]
    expected = 0.0 if solver == "split" else THRUST / MASS
    np.testing.assert_allclose(difference, [0.0, expected, 0.0], rtol=1e-9, atol=1e-13)


@every_backend
@pytest.mark.parametrize("switch", ("device", "mode"))
@every_device
def test_a_disabled_device_does_nothing(device: str, switch: str, backend: str) -> None:
    """Switched off on the device or by the active mode: no reading, or no force or torque."""
    satellite = _satellite(**{f"off_{switch}": device})
    history = _single(backend, satellite)
    own = history[OUTPUT[device]]
    assert np.isnan(own).all() if device in SENSORS else not np.any(own)
    # Sensor readings are independent here (no estimator), so none may disappear too.
    for other in set(SENSORS) - {device}:
        assert np.isfinite(history[OUTPUT[other]]).all(), other
