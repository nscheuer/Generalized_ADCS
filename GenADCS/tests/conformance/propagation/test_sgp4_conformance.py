"""simulate() with an SGP4 orbit on the split Solver, in every backend.

Expected orbit rows are Skyfield 1.55 ``EarthSatellite.at`` GCRS vectors for
SGP4-VER case 28057 at its epoch and 1.25 days later (independent of GenADCS;
see ``tests/conformance/propagation/sgp4_reference.py``).  The package's frame model is within
0.17 arcsec of Skyfield's, so rows must agree to 0.17 arcsec of arc + 1 m.
"""

import math
import warnings
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    NRLMSISE00,
    AttitudeSolver,
    AttitudeState,
    DynamicsConfig,
    Environment,
    OrbitalSolver,
    OrbitalState,
    RK4AttitudePropagator,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    SGP4OrbitalPropagator,
    Solver,
    State,
    Thruster,
    simulate,
)
from GenADCS.backends.python.dynamics import (
    ProjectedAreaDragForceModel,
    ProjectedAreaDragTorqueModel,
    SentmanDragForceModel,
    SentmanDragTorqueModel,
    ZonalForceModel,
)
from GenADCS.backends.python.propagation import ReferenceAttitudePropagator
from GenADCS.backends.shared.split_solver import ThrusterForceIgnoredWarning
from GenADCS.tests.conformance.propagation.sgp4_reference import GCRF_CASES, TEME_CASES

BACKENDS = ("Python", "C", "Rust")
ARCSEC = math.pi / 648000.0
LINE1, LINE2, EPOCH, R0, V0 = GCRF_CASES[4]
_, _, LATER, R1, V1 = GCRF_CASES[5]
TF = (LATER - EPOCH) * 86400.0  # 1.25 days


def _setup(**geometry):
    state = State(
        AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.01]),
        # Placeholder orbit: SGP4 replaces it at the initial epoch.
        OrbitalState.from_cartesian([7.0e6, 0.0, 0.0], [0.0, 7.5e3, 0.0], EPOCH),
    )
    satellite = Satellite(SatelliteGeometry(10.0, np.diag([0.1, 0.12, 0.08]), **geometry))
    return state, satellite


def _solver(attitude, tle=(LINE1, LINE2), dt=60.0, tf=TF):
    return Solver(
        orbital=OrbitalSolver(SGP4OrbitalPropagator(dt, tle)),
        attitude=AttitudeSolver(attitude),
        tf=tf,
    )


def _close(row, expected, scale):
    return np.linalg.norm(row - expected) < 0.17 * ARCSEC * np.linalg.norm(expected) + scale


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("attitude", ["rk4", "reference"])
def test_split_solver_records_sgp4_rows(backend: str, attitude: str) -> None:
    state, satellite = _setup()
    propagator = (
        RK4AttitudePropagator(60.0)
        if attitude == "rk4"
        else ReferenceAttitudePropagator(60.0, "nadir")
    )
    result = simulate(
        satellite, Environment(), DynamicsConfig(), state, _solver(propagator),
        backend=backend,
        resultsformat=ResultsFormat(N=1800, satellite_position=True, satellite_velocity=True),
    )
    samples = result.satellites["sat_000"]
    np.testing.assert_allclose(samples.times_s, [0.0, TF])
    position = samples.fields["satellite_position"]
    velocity = samples.fields["satellite_velocity"]
    assert _close(position[0], np.asarray(R0), 1.0)
    assert _close(position[-1], np.asarray(R1), 1.0)
    assert _close(velocity[0], np.asarray(V0), 1e-3)
    assert _close(velocity[-1], np.asarray(V1), 1e-3)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("drag", ["force", "torque"])
def test_orbit_forces_are_rejected_and_drag_sets_bstar(backend: str, drag: str) -> None:
    state, satellite = _setup()
    environment = Environment()
    zonal = DynamicsConfig(forces=[ZonalForceModel(satellite.geometry, environment)])
    with pytest.raises(ValueError, match="cannot apply zonal gravity terms"):
        simulate(
            satellite, environment, zonal, state,
            _solver(RK4AttitudePropagator(60.0), tf=120.0), backend=backend,
        )
    # Without a TLE, the drag model's panels and mass set B* for the fit:
    # 0.5 * 0.15696615 * (2.2 * 0.04 / 4) / 10 kg = 1.7266e-4 by hand.  A drag
    # torque alone is enough, as 0.2.2's drag torque disturbance was.
    panel = SatellitePanel(
        position=(0.1, 0.0, 0.0), orientation=(0.0, math.pi / 2, 0.0),
        dimensions=(0.2, 0.2), eta_s=0.0, eta_d=0.0, eta_a=1.0, cd=2.2,
    )
    state, satellite = _setup(panels=[panel])
    state = State(state.attitude, OrbitalState.from_cartesian(R0, V0, EPOCH))
    environment = Environment(atmosphere=NRLMSISE00())
    drag = (
        DynamicsConfig(forces=[ProjectedAreaDragForceModel(satellite.geometry)])
        if drag == "force"
        else DynamicsConfig(torques=[ProjectedAreaDragTorqueModel(satellite.geometry)])
    )
    propagator = SGP4OrbitalPropagator(60.0)
    solver = Solver(
        orbital=OrbitalSolver(propagator),
        attitude=AttitudeSolver(RK4AttitudePropagator(60.0)),
        tf=120.0,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r".*B\* is set to 0")
        simulate(satellite, environment, drag, state, solver, backend=backend)
    assert propagator.bstar == pytest.approx(0.5 * 0.15696615 * 2.2 * 0.04 / 4 / 10.0, rel=1e-12)
    assert propagator.tle[0][53:61] == " 17266-3"
    assert propagator.fit_residual_m <= 20.0


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("force", "torque", "bstar"),
    [
        ("sentman", None, None),
        (None, "sentman", None),
        ("sentman", "sentman", None),
        ("sentman", "projected", None),
        ("projected", "sentman", None),
        ("sentman", "sentman", 4e-4),
    ],
)
def test_only_projected_drag_supplies_bstar(
    backend: str, force: str | None, torque: str | None, bstar: float | None
) -> None:
    panel = SatellitePanel(
        position=(0.1, 0.0, 0.0), orientation=(0.0, 0.0, 0.0), dimensions=(0.2, 0.2), cd=2.2
    )
    initial, satellite = _setup(panels=[panel])
    state = State(initial.attitude, OrbitalState.from_cartesian(R0, V0, EPOCH))
    geometry = satellite.geometry
    forces = {"sentman": SentmanDragForceModel, "projected": ProjectedAreaDragForceModel}
    torques = {"sentman": SentmanDragTorqueModel, "projected": ProjectedAreaDragTorqueModel}
    dynamics = DynamicsConfig(
        forces=[] if force is None else [forces[force](geometry)],
        torques=[] if torque is None else [torques[torque](geometry)],
    )
    propagator = SGP4OrbitalPropagator(60.0, bstar=bstar)
    solver = Solver(
        orbital=OrbitalSolver(propagator),
        attitude=AttitudeSolver(RK4AttitudePropagator(60.0)),
        tf=120.0,
        progress=False,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        simulate(
            satellite,
            Environment(atmosphere=NRLMSISE00()),
            dynamics,
            state,
            solver,
            backend=backend,
        )
    projected = "projected" in (force, torque)
    expected = 0.15696615 * 2.2 * 0.04 / (8.0 * 10.0) if projected else 0.0
    assert propagator.bstar == pytest.approx(expected if bstar is None else bstar)
    assert sum("no bstar" in str(w.message) for w in caught) == int(not projected and bstar is None)


@pytest.mark.parametrize("backend", BACKENDS)
def test_thrusters_follow_the_split_solver_opt_in(backend: str) -> None:
    # SGP4 cannot apply thrust either; Solver(ignore_thruster_force=True)
    # accepts the thruster as on the Keplerian split solver, and the orbit
    # stays the SGP4 orbit (same Skyfield rows as without a thruster).
    state, _ = _setup()
    thruster = Thruster(
        position=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0),
        thrust=0.5, isp=220.0, enabled=True,
    )
    satellite = Satellite(
        SatelliteGeometry(10.0, np.diag([0.1, 0.12, 0.08])),
        adcs=ADCSSubsystem(thrusters=[thruster]),
    )
    with pytest.raises(ValueError, match="cannot apply thruster thrust") as error:
        simulate(
            satellite, Environment(), DynamicsConfig(), state,
            _solver(RK4AttitudePropagator(60.0), tf=120.0), backend=backend,
        )
    assert "ignore_thruster_force=True" in str(error.value)
    solver = Solver(
        orbital=OrbitalSolver(SGP4OrbitalPropagator(60.0, (LINE1, LINE2))),
        attitude=AttitudeSolver(RK4AttitudePropagator(60.0)),
        tf=TF,
        ignore_thruster_force=True,
    )
    with pytest.warns(ThrusterForceIgnoredWarning):
        result = simulate(
            satellite, Environment(), DynamicsConfig(), state, solver,
            backend=backend,
            resultsformat=ResultsFormat(N=1800, satellite_position=True),
        )
    position = result.satellites["sat_000"].fields["satellite_position"]
    assert _close(position[0], np.asarray(R0), 1.0)
    assert _close(position[-1], np.asarray(R1), 1.0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shift", [1e-5, 3e-5])
def test_simulate_resumes_a_stepped_sgp4_orbit(backend: str, shift: float) -> None:
    # The two shifts round down and up at this Julian date. The time axis
    # restarts at zero, but the TLE must keep the full time since its epoch.
    state, satellite = _setup()
    env, dyn = Environment(), DynamicsConfig()
    previous = SGP4OrbitalPropagator(shift, (LINE1, LINE2)).step(state, env, dyn)
    result = simulate(
        satellite, env, dyn, previous,
        _solver(RK4AttitudePropagator(0.5), dt=0.5, tf=1.0),
        backend=backend, resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True),
    ).satellites["sat_000"]
    np.testing.assert_array_equal(result.times_s, [0.0, 0.5, 1.0])
    pos, vel = result.satellite_position, result.satellite_velocity
    np.testing.assert_allclose(pos[0], previous.orbit.position, rtol=0, atol=1e-6)
    np.testing.assert_allclose(vel[0], previous.orbit.velocity, rtol=0, atol=1e-9)
    # Displacements from epoch in TEME, sgp4 2.27 Satrec.sgp4_tsince.
    # Allow for the small rotation into GCRF over the one-second run.
    expected = (
        [0.074658118, 3732.980965098, 7465.889205835] if shift == 1e-5
        else [0.223974322, 3733.130281398, 7466.038522194]
    )
    epoch = OrbitalState.from_tle(LINE1, LINE2)
    np.testing.assert_allclose(np.linalg.norm(pos - epoch.position, axis=1), expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize("backend", ["python", "cpp", "rust"])
def test_fit_uses_the_stepped_epoch(backend: str) -> None:
    from importlib import import_module

    cls = import_module(f"GenADCS.backends.{backend}.propagation").SGP4OrbitalPropagator
    state, _ = _setup()
    if backend == "rust":
        from GenADCS.backends.rust.state import State as RustState

        state = RustState.from_python(state)
    env, dyn = Environment(), DynamicsConfig()
    previous = cls(1e-5, (LINE1, LINE2)).step(state, env, dyn)
    fitted = cls(0.5, bstar=0.0)
    _, rows = fitted.integrate(previous, env, dyn, 0.0)
    distance = np.linalg.norm(rows[0, 7:10] - previous.orbit.position)
    assert fitted.fit_residual_m == pytest.approx(distance, rel=0, abs=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_sgp4_error_mid_run_raises(backend: str) -> None:
    # SGP4-VER case 29141 decays (SGP4 error 6) between 220 and 440 minutes.
    line1, line2, rows = TEME_CASES[9]
    epoch = 2453735.5 + 170.26783845  # 0 Jan 2006 + day 170.26783845
    state, satellite = _setup()
    state = State(state.attitude, OrbitalState.from_cartesian([7e6, 0, 0], [0, 7.5e3, 0], epoch))
    with pytest.raises(ValueError, match="SGP4 error 6"):
        simulate(
            satellite, Environment(), DynamicsConfig(), state,
            _solver(RK4AttitudePropagator(60.0), (line1, line2), tf=rows[-1][0] * 60.0),
            backend=backend,
        )


@pytest.mark.parametrize("backend", ["python", "cpp", "rust"])
@pytest.mark.parametrize(
    "dt, count, displacement_m",
    [
        (1e-5, 1, 0.074658118),
        (0.1, 1, 746.581094392),
        (1e-5, 1000, 74.658105533),
        (0.1, 1000, 746283.222013239),
        (60.0, 2, 895370.007564661),
    ],
)
def test_standalone_step_keeps_elapsed_seconds(
    backend: str, dt: float, count: int, displacement_m: float
) -> None:
    from importlib import import_module

    cls = import_module(f"GenADCS.backends.{backend}.propagation").SGP4OrbitalPropagator
    state, _ = _setup()
    if backend == "rust":
        from GenADCS.backends.rust.state import State as RustState

        state = RustState.from_python(state)
    env, dynamics = Environment(), DynamicsConfig()
    prop = cls(dt, (LINE1, LINE2))
    current = state
    for _ in range(count):
        current = prop.step(current, env, dynamics)
    stepped = current.orbit
    tf = count * dt
    _, rows = prop.integrate(state, env, dynamics, tf, record_every=count)
    assert stepped.julian_date == EPOCH + tf / 86400.0
    # TEME displacement from sgp4 2.27 Satrec.sgp4_tsince at 0 and tf/60
    # minutes. Allow for frame rotation, up to 5 mm over the two-minute case.
    distance = np.linalg.norm(stepped.position - rows[0, 7:10])
    assert distance == pytest.approx(displacement_m, rel=0, abs=1e-4 if tf < 1 else 5e-3)
    np.testing.assert_allclose(stepped.position, rows[-1, 7:10], rtol=0, atol=1e-6)
    np.testing.assert_allclose(stepped.velocity, rows[-1, 10:13], rtol=0, atol=1e-9)


@pytest.mark.parametrize("backend", ["python", "cpp", "rust"])
def test_standalone_step_keeps_each_orbits_epoch(backend: str) -> None:
    from importlib import import_module

    cls = import_module(f"GenADCS.backends.{backend}.propagation").SGP4OrbitalPropagator
    first, _ = _setup()
    other, _ = _setup()
    other.orbit.julian_date += 0.125
    if backend == "rust":
        from GenADCS.backends.rust.state import State as RustState

        first, other = RustState.from_python(first), RustState.from_python(other)
    env, dynamics = Environment(), DynamicsConfig()
    dt = 1e-5
    prop = cls(dt, (LINE1, LINE2))
    a = prop.step(first, env, dynamics)
    b = prop.step(other, env, dynamics)
    a2 = prop.step(a, env, dynamics)
    b2 = prop.step(b, env, dynamics)
    # Each pair of steps still fits inside the rounding interval of its date.
    for start, one, two in [(first, a, a2), (other, b, b2)]:
        _, reference = prop.integrate(start, env, dynamics, 2 * dt)
        np.testing.assert_allclose(two.orbit.position, reference[-1, 7:10], rtol=0, atol=1e-6)
        times, resumed = prop.integrate(one, env, dynamics, dt)
        np.testing.assert_array_equal(times, [0.0, dt])
        np.testing.assert_allclose(resumed[:, 7:13], reference[1:, 7:13], rtol=0, atol=1e-6)
    # Replacing the public date must discard the old date's remainder.
    a.orbit.julian_date = other.orbit.julian_date
    restarted = prop.step(a, env, dynamics)
    np.testing.assert_allclose(restarted.orbit.position, b.orbit.position, rtol=0, atol=1e-6)


@pytest.mark.parametrize("backend", ["python", "cpp", "rust"])
def test_standalone_integrate_and_step_apply_the_force_rule(backend: str) -> None:
    from importlib import import_module

    cls = import_module(f"GenADCS.backends.{backend}.propagation").SGP4OrbitalPropagator
    state, satellite = _setup()
    environment = Environment()
    zonal = DynamicsConfig(forces=[ZonalForceModel(satellite.geometry, environment)])
    given = cls(60.0, (LINE1, LINE2))
    with pytest.raises(ValueError, match="cannot apply zonal gravity terms"):
        given.integrate(state, environment, zonal, 120.0)
    with pytest.raises(ValueError, match="cannot apply zonal gravity terms"):
        given.step(state, environment, zonal)
    # A drag model is accepted, but without the satellite mass B* cannot be
    # derived, so a fitted propagator says so and uses 0.
    state = State(state.attitude, OrbitalState.from_cartesian(R0, V0, EPOCH))
    drag = DynamicsConfig(torques=[ProjectedAreaDragTorqueModel(satellite.geometry)])
    fitted = cls(60.0)
    with pytest.warns(UserWarning, match="cannot derive B\\* from the drag model"):
        fitted.integrate(state, environment, drag, 120.0)
    assert fitted.bstar == 0.0


@pytest.mark.parametrize("backend", ["python", "cpp", "rust"])
@pytest.mark.parametrize(
    "tf, stride, expected",
    [
        (0.0, 1, [0.0]),
        (5e-13, 1, [0.0, 5e-13]),
        (0.3, 1, [0.0, 0.1, 0.2, 0.3]),
        (0.3000000000001, 1, [0.0, 0.1, 0.2, 3 * 0.1, 0.3000000000001]),
        (0.35, 2, [0.0, 0.2, 0.35]),
    ],
)
def test_standalone_sgp4_preserves_partial_endpoints(
    backend: str, tf: float, stride: int, expected: list[float]
) -> None:
    from importlib import import_module

    cls = import_module(f"GenADCS.backends.{backend}.propagation").SGP4OrbitalPropagator
    state, _ = _setup()
    prop = cls(0.1, (LINE1, LINE2))
    times, rows = prop.integrate(state, Environment(), DynamicsConfig(), tf, stride)
    np.testing.assert_array_equal(times, expected)
    assert len(rows) == len(expected)


def test_tle_conversion_and_first_fit_use_earth_gm(propagation_backend) -> None:
    # A circular orbit with exactly 15 revolutions per day. The first fit
    # formats its osculating elements before applying any SGP4 correction.
    mu = 3.986004415e14
    radius = (mu * (86400.0 / (2.0 * math.pi * 15.0)) ** 2) ** (1.0 / 3.0)
    orbit = propagation_backend.state.OrbitalState.from_cartesian(
        [radius, 0, 0], [0, math.sqrt(mu / radius), 0], EPOCH
    )
    lines, _, _ = propagation_backend.propagation.fit_tle(orbit, fit_iterations=1)
    assert orbit.to_tle()[1][52:63] == "15.00000000"
    assert lines[1][52:63] == "15.00000000"


# GCRF unit position and velocity rotated offline with Skyfield 1.55:
# TEME.rotation_at(load.timescale(builtin=True).utc(year, 1, 1)) @ vector.
# The circular cases avoid solving Kepler's equation. Reading the printed
# geometry directly keeps the SGP4 mean-element correction out of the test.
@pytest.mark.parametrize(
    "jd, epoch, radius, direction, expected_r, expected_v",
    [
        (
            2441317.5,
            "72001.00000000",
            7.0e6,
            [0.0, 0.8, 0.6],
            [0.999976772074, -0.006260934014, -0.002693699783],
            [0.006624929119, 0.799965039541, 0.600010038104],
        ),
        (
            2451544.5,
            "00001.00000000",
            26.5e6,
            [0.0, -0.6, 0.8],
            [0.999999999633, -0.000000316623, -0.000027078571],
            [0.000021473344, -0.599977634096, 0.800016773651],
        ),
        (
            2461041.5,
            "26001.00000000",
            7.0e6,
            [0.0, 0.8, 0.6],
            [0.999979878769, 0.005814371840, 0.002536757336],
            [-0.006173494949, 0.799958647348, 0.600023374955],
        ),
    ],
)
def test_to_tle_rotates_position_and_velocity_to_teme(
    state_backend: Any,
    jd: float,
    epoch: str,
    radius: float,
    direction: list[float],
    expected_r: list[float],
    expected_v: list[float],
) -> None:
    speed = math.sqrt(3.986004415e14 / radius)
    orbit = state_backend.OrbitalState.from_cartesian(
        [radius, 0.0, 0.0], speed * np.array(direction), jd
    )
    line1, line2 = orbit.to_tle()
    assert line1[18:32] == epoch
    assert line2[26:33] == "0000000"
    inc = math.radians(float(line2[8:16]))
    node = math.radians(float(line2[17:25]))
    u = math.radians(float(line2[34:42]) + float(line2[43:51]))
    ascending = np.array([math.cos(node), math.sin(node), 0.0])
    normal = np.array(
        [math.sin(node) * math.sin(inc), -math.cos(node) * math.sin(inc), math.cos(inc)]
    )
    transverse = np.cross(normal, ascending)
    r = math.cos(u) * ascending + math.sin(u) * transverse
    v = math.cos(u) * transverse - math.sin(u) * ascending
    # Frame-model difference plus half a printed unit in i, node and u.
    tolerance = 0.17 * ARCSEC + 3 * math.radians(0.00005)
    assert np.linalg.norm(r - expected_r) < tolerance
    assert np.linalg.norm(v - expected_v) < tolerance


def test_to_tle_rejects_epoch_before_utc_table(state_backend: Any) -> None:
    orbit = state_backend.OrbitalState.from_cartesian(
        [7.0e6, 0, 0], [0, 7500, 0], 2441317.5 - 1 / 86400
    )
    with pytest.raises(ValueError, match="1972-01-01"):
        orbit.to_tle()


def test_to_tle_rejects_escape_speed(state_backend) -> None:
    radius = 6_778_137.0
    speed = math.sqrt(2 * 3.986004415e14 / radius)
    orbit = state_backend.OrbitalState.from_cartesian([radius, 0, 0], [0, speed, 0], EPOCH)
    with pytest.raises(ValueError, match="require a bound orbit"):
        orbit.to_tle()


@pytest.mark.parametrize(
    "eccentricity, motion, field",
    [
        (0.99999996, 15.0, "eccentricity"),
        (0.0, 99.999999999, "mean motion"),
        (0.0, 1e-9, "mean motion"),
        (0.9999999, 15.0, None),
        (0.0, 99.99999999, None),
        (0.0, 1e-8, None),
    ],
)
def test_to_tle_checks_rounded_fields(state_backend, eccentricity, motion, field) -> None:
    # Synthetic apoapsis states from Kepler's third law and vis-viva.
    mu = 3.986004415e14
    a = (mu * (86400.0 / (2.0 * math.pi * motion)) ** 2) ** (1.0 / 3.0)
    radius = a * (1.0 + eccentricity)
    speed = math.sqrt(mu * (1.0 - eccentricity) / radius)
    orbit = state_backend.OrbitalState.from_cartesian([radius, 0, 0], [0, speed, 0], EPOCH)
    if field is not None:
        with pytest.raises(ValueError, match=f"{field} cannot be represented"):
            orbit.to_tle()
        return
    _, line2 = orbit.to_tle()
    assert len(line2) == 69
    assert int(line2[26:33]) == round(eccentricity * 1e7)
    assert float(line2[52:63]) == motion


@pytest.mark.parametrize(
    "value,field",
    [
        (0.0, " 00000-0"),
        (2.8098e-5, " 28098-4"),
        (1e-10, " 10000-9"),
        (1e-11, " 01000-9"),
        (-1e-12, "-00100-9"),
        (1e-14, " 00001-9"),
        (1.5e-14, " 00002-9"),
        (-2.5e-14, "-00002-9"),
        (9.99996e-10, " 10000-8"),
        (5e-15, None),
        (-1e-16, None),
    ],
)
def test_fit_tle_bstar_precision(propagation_backend: Any, value: float, field: str | None) -> None:
    # At exponent -9 the last digit represents 1e-14. Ties round to even.
    # Reject nonzero inputs that would silently round to zero drag.
    orbit = propagation_backend.state.OrbitalState.from_cartesian(R0, V0, EPOCH)
    prop = propagation_backend.propagation
    if field is None:
        with pytest.raises(ValueError, match="bstar magnitude cannot be represented"):
            prop.fit_tle(orbit, bstar=value)
        return
    lines, _, _ = prop.fit_tle(orbit, bstar=value)
    assert lines[0][53:61] == field
    parsed = prop.SGP4OrbitalPropagator(dt=60.0, tle=lines).bstar
    again, _, _ = prop.fit_tle(orbit, bstar=parsed)
    assert again[0][53:61] == field


@pytest.mark.parametrize(
    "line2",
    [
        "2 99999 179.9000   0.0000 0000000   0.0000   0.0000 14.82366875000003",
        "2 99999 179.8500   0.0000 0000000   0.0000   0.0000 14.82366875000007",
    ],
)
def test_fit_tle_converges_near_retrograde(propagation_backend: Any, line2: str) -> None:
    line1 = "1 99999U 00000A   26001.00000000  .00000000  00000-0  00000-0 0  9994"
    state = propagation_backend.state.OrbitalState
    orbit = state.from_tle(line1, line2)
    prop = propagation_backend.propagation
    # The source TLE proves the state is representable. The old mixed-frame
    # iteration could leave the elliptic domain or report spurious decay.
    lines, residual, best_pass = prop.fit_tle(orbit)
    fitted = state.from_tle(*lines)
    miss = math.dist(fitted.position, orbit.position)
    assert residual == pytest.approx(miss, abs=1e-6)
    assert 0 < best_pass <= 20
    assert residual <= 20.0
    bound = prop.SGP4OrbitalPropagator(dt=60.0, bstar=0.0)
    bound.bind(orbit)
    assert bound.fit_residual_m == pytest.approx(residual, abs=1e-6)
    assert bound.fit_passes == best_pass


def test_fit_tle_rejects_failed_first_trial(propagation_backend: Any) -> None:
    # A circular trajectory below the surface fails SGP4 at the epoch.
    radius = 6.2e6
    speed = math.sqrt(3.986004415e14 / radius)
    orbit = propagation_backend.state.OrbitalState.from_cartesian(
        [radius, 0.0, 0.0], [0.0, speed, 0.0], EPOCH
    )
    with pytest.raises(ValueError, match="satellite has decayed"):
        propagation_backend.propagation.fit_tle(orbit)
