"""The configured SPK must drive integration, sensors and pointing on each backend."""

import struct
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from GenADCS import OnboardInputs
from GenADCS import (
    DE421,
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.dynamics import LunisolarForceModel
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    After,
    InEclipse,
    Mode,
    NoController,
    Not,
    OBCStateMachine,
    OBCSubsystem,
    SunAngleAbove,
    SunAngleBelow,
    Transition,
    Trigger,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import SunGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import CoarseSunSensor
from GenADCS.backends.python.propagation import ReferenceAttitudePropagator

BACKENDS = ("Python", "C", "Rust")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
EARTH_MU = 3.986004415e14
SUN_M = np.array([1.5e11, 0.0, 0.0])
MOON_M = np.array([0.0, 1.2e8, 0.0])
POSITION = np.array([7.0e6, 0.0, 0.0])
VELOCITY = np.array([0.0, 7500.0, 0.0])


@pytest.fixture
def kernel(tmp_path: Path) -> Path:
    """Tiny type-2 SPK with constant positions over two days around J2000."""
    # DAF file record, summary record, names record, then four 12-word
    # segments. Each segment has one record with two coefficients per axis.
    raw = bytearray(4096)
    struct.pack_into("<8sii", raw, 0, b"DAF/SPK ", 2, 6)
    struct.pack_into("<iii8s", raw, 76, 2, 2, 433, b"LTL-IEEE")
    struct.pack_into("<ddd", raw, 1024, 0, 0, 4)
    bodies = (
        (3, 0, np.zeros(3)),
        (399, 3, np.zeros(3)),
        (10, 0, SUN_M),
        (301, 3, MOON_M),
    )
    for i, (target, center, position) in enumerate(bodies):
        first = 385 + 12 * i
        descriptor = (-86400, 86400, target, center, 1, 2, first, first + 11)
        struct.pack_into("<dd6i", raw, 1048 + i * 40, *descriptor)
        x, y, z = position / 1000.0
        record = (0, 86400, x, 0, y, 0, z, 0)
        directory = (-86400, 172800, len(record), 1)
        struct.pack_into("<12d", raw, 8 * (first - 1), *record, *directory)
    path = tmp_path / "custom positions.bsp"
    path.write_bytes(raw)
    return path


def _state(jd: float = 2451545.0) -> State:
    return State(
        AttitudeState(IDENTITY, np.zeros(3)),
        OrbitalState.from_cartesian(POSITION, VELOCITY, jd),
    )


def _third_body(r: np.ndarray) -> np.ndarray:
    result = np.zeros(3)
    for body, mu in ((SUN_M, 1.32712440018e20), (MOON_M, 4.902800076e12)):
        offset = body - r
        result += mu * (
            offset / np.linalg.norm(offset) ** 3 - body / np.linalg.norm(body) ** 3
        )
    return result


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("fleet", (False, True))
def test_lunisolar_orbit_and_report_use_same_file(
    kernel: Path, backend: str, fleet: bool
) -> None:
    """Compare the integrated orbit and recorded force to independent dynamics."""

    def rhs(_time: float, state: np.ndarray) -> np.ndarray:
        r = state[:3]
        return np.r_[state[3:], -EARTH_MU * r / np.linalg.norm(r) ** 3 + _third_body(r)]

    ref = solve_ivp(
        rhs, (0, 60), np.r_[POSITION, VELOCITY], method="DOP853", rtol=1e-13, atol=1e-10
    )
    assert ref.success
    model = DE421(kernel)
    geometry = SatelliteGeometry(8.0, np.eye(3))
    run = simulate_constellation if fleet else simulate
    result = run(
        Satellite(geometry),
        Environment(ephemeris=model),
        DynamicsConfig(forces=[LunisolarForceModel(geometry, model)], torques=[]),
        [_state(), _state()] if fleet else _state(),
        CoupledSolver(CoupledRK4Propagator(1.0), tf=60.0, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(satellite_position=True, lunisolar_force=True),
    )
    assert len(result.satellites) == (2 if fleet else 1)
    for sat in result.satellites.values():
        np.testing.assert_allclose(
            sat.lunisolar_force[0], 8 * _third_body(POSITION), rtol=1e-10
        )
        np.testing.assert_allclose(
            sat.satellite_position[-1], ref.y[:3, -1], rtol=0, atol=1e-5
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_lunisolar_file_must_match_environment(kernel: Path, backend: str) -> None:
    geometry = SatelliteGeometry(8.0, np.eye(3))
    forces = [LunisolarForceModel(geometry, DE421())]
    with pytest.raises(ValueError, match="ephemeris differs"):
        simulate(
            Satellite(geometry),
            Environment(ephemeris=DE421(kernel)),
            DynamicsConfig(forces=forces, torques=[]),
            _state(),
            CoupledSolver(CoupledRK4Propagator(1.0), tf=1.0, progress=False),
            backend=backend,
        )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", ("sensor", "goal", "obc", "reference"))
def test_sun_consumer_without_solar_forces(
    kernel: Path, backend: str, case: str
) -> None:
    """Use each consumer alone so a different one cannot preload the file."""
    adcs = ADCSSubsystem()
    obc = None
    solver = CoupledSolver(CoupledRK4Propagator(1.0), tf=2.0, progress=False)
    if case == "sensor":
        adcs.sensors = [
            CoarseSunSensor(
                np.zeros(3),
                IDENTITY,
                IDENTITY,
                np.array([1.0, 0.0, 0.0]),
                1.0,
                2.0,
                1e-12,
                0.0,
                np.pi / 2,
            )
        ]
        fields = ResultsFormat(coarse_sun_sensor_clean=True)
    elif case == "goal":
        adcs.state_machine = ADCSStateMachine(
            initial="point",
            modes=[ADCSMode("point", goal=SunGoal(), controller=NoController())],
        )
        fields = ResultsFormat(goal_attitude=True)
    elif case == "obc":
        obc = OBCSubsystem(
            state_machine=OBCStateMachine(
                initial="idle",
                modes=[Mode("idle"), Mode("aligned")],
                transitions=[
                    Transition("idle", "aligned", SunAngleBelow((1.0, 0.0, 0.0), 1.0))
                ],
            )
        )
        fields = ResultsFormat(obc_mode=True)
    else:
        solver = Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(1.0)),
            attitude=AttitudeSolver(ReferenceAttitudePropagator(1.0, "sun")),
            tf=2.0,
            progress=False,
        )
        fields = ResultsFormat(satellite_attitude=True)
    row = simulate(
        Satellite(SatelliteGeometry(8.0, np.eye(3)), adcs=adcs, obc=obc),
        Environment(ephemeris=DE421(kernel)),
        DynamicsConfig(forces=[], torques=[]),
        _state(),
        solver,
        backend=backend,
        resultsformat=fields,
        onboard_inputs=OnboardInputs(attitude="ideal", orbit="ideal"),
    ).satellites["sat_000"]
    if case == "sensor":
        np.testing.assert_allclose(
            row.coarse_sun_sensor_clean[0], 1.0, atol=1e-12, rtol=0
        )
    elif case == "obc":
        assert row.obc_mode[0, 0] == 1
    else:
        q = row.goal_attitude if case == "goal" else row.satellite_attitude
        w, x, y, z = q[0]
        # The inertial +X Sun must be along body +Z.
        assert 2 * (x * z - w * y) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(("backend", "module"), [("C", "cpp"), ("Rust", "rust")])
def test_native_ephemeris_preserves_relative_path(
    kernel: Path, backend: str, module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file selected by the native binding survives changing directories."""
    monkeypatch.chdir(kernel.parent)
    model = import_module(f"GenADCS.backends.{module}.environment").DE421(kernel.name)
    monkeypatch.chdir(kernel.parent.parent)
    assert Path(model.filepath).samefile(kernel)
    row = simulate(
        Satellite(SatelliteGeometry(8.0, np.eye(3))),
        Environment(ephemeris=model),
        DynamicsConfig(forces=[], torques=[]),
        _state(),
        Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(1.0)),
            attitude=AttitudeSolver(ReferenceAttitudePropagator(1.0, "sun")),
            tf=2.0,
            progress=False,
        ),
        backend=backend,
        resultsformat=ResultsFormat(satellite_attitude=True),
    ).satellites["sat_000"]
    w, x, y, z = row.satellite_attitude[0]
    assert 2 * (x * z - w * y) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("source", ("python", "cpp", "rust"))
def test_python_prediction_uses_native_sun_file(kernel: Path, source: str) -> None:
    """The estimator alone expects SRP from a constant +X Sun in the test file."""
    from GenADCS import SatellitePanel
    from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF

    model = import_module(f"GenADCS.backends.{source}.environment").DE421(kernel)
    estimate = AttitudeMEKF(
        IDENTITY, np.zeros(3), 1e-6 * np.eye(6), 0.0, disturbance_torques=("srp",)
    )
    # Absorbing surface facing +X at +Y, with a +Z moment from the -X force.
    panel = SatellitePanel((0.0, 0.5, 0.0), (0.0, np.pi / 2, 0.0), (1.0, 1.0))
    sat = Satellite(
        SatelliteGeometry(8.0, np.eye(3), [panel]), ADCSSubsystem(estimator=estimate, N=1)
    )
    step = 0.01
    result = simulate(
        sat,
        Environment(ephemeris=model),
        DynamicsConfig(),
        _state(),
        CoupledSolver(CoupledRK4Propagator(step), tf=step, progress=False),
        backend="Python",
        resultsformat=ResultsFormat(estimated_rate=True),
        onboard_inputs=OnboardInputs(orbit="ideal"),
    ).satellites["sat_000"]
    pressure = 1361.0 / 299_792_458.0 * (149_597_870_700.0 / (SUN_M[0] - POSITION[0])) ** 2
    assert result.estimated_rate is not None
    assert result.estimated_rate[-1, 2] == pytest.approx(0.5 * pressure * step, rel=1e-6, abs=0.0)


def _obc_modes(
    backend: str, trigger: Trigger, jd: float, ephemeris: DE421 | None = None
) -> np.ndarray:
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="idle",
            modes=[Mode("idle"), Mode("active")],
            transitions=[Transition("idle", "active", trigger)],
        )
    )
    row = simulate(
        Satellite(SatelliteGeometry(8.0, np.eye(3)), obc=obc),
        Environment(ephemeris=ephemeris),
        DynamicsConfig(forces=[], torques=[]),
        _state(jd),
        CoupledSolver(CoupledRK4Propagator(1.0), tf=2.0, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(obc_mode=True),
        onboard_inputs=OnboardInputs(attitude="ideal", orbit="ideal"),
    ).satellites["sat_000"]
    return row.obc_mode[:, 0]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "trigger",
    (
        InEclipse(),
        Not(InEclipse()),
        SunAngleBelow((1.0, 0.0, 0.0), 1.0),
        SunAngleAbove((1.0, 0.0, 0.0), 1.0),
    ),
)
def test_obc_missing_sun_at_start(backend: str, trigger: Trigger) -> None:
    """An unavailable Sun must not make a negated eclipse trigger true."""
    with pytest.raises(ValueError, match=r"UTC JD.*2480000\.5"):
        _obc_modes(backend, trigger, 2480000.5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_obc_time_conversion_before_leap_seconds(backend: str) -> None:
    # DE421 includes this date but UTC conversion starts on 1972-01-01.
    with pytest.raises(ValueError, match=r"UTC JD.*2441316\.5"):
        _obc_modes(backend, InEclipse(), 2441316.5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_obc_needs_sun_at_each_tick(kernel: Path, backend: str) -> None:
    # The file ends at JD 2451546 TDB. At J2000, TDB is about 64.184 s
    # ahead of UTC, so the first tick is covered and the next is not.
    start = 2451546.0 - 65.0 / 86400.0
    with pytest.raises(ValueError, match=r"UTC JD.*2451545\.99925"):
        _obc_modes(backend, InEclipse(), start, DE421(kernel))


@pytest.mark.parametrize("backend", BACKENDS)
def test_obc_timer_without_sun_outside_coverage(backend: str) -> None:
    np.testing.assert_array_equal(_obc_modes(backend, After(1.0), 2480000.5), [0, 1, 1])
