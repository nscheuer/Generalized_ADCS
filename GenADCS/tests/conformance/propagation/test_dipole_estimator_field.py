"""A dipole state needs a magnetic field even with no magnetic hardware."""

from importlib import import_module

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS import (
    DE421,
    IGRF14,
    WMM,
    ADCSSubsystem,
    AttitudeState,
    AugmentedAttitudeMEKF,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    Magnetorquer,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import FineSunSensor, Gyroscope
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import quaternion_to_dcm
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("location", ("subsystem", "mode", "fleet"))
def test_residual_dipole_estimator_requires_field(backend: str, location: str) -> None:
    """Validate even a later member of a fleet, independent of the result fields."""
    q = np.array([1.0, 0.0, 0.0, 0.0])
    estimator = AugmentedAttitudeMEKF(
        q,
        np.zeros(3),
        1e-5 * np.eye(9),
        0.0,
        estimate_residual_dipole=True,
        initial_residual_dipole=np.array([0.0, 0.0, 1.0]),
    )
    if location == "mode":
        mode = ADCSMode(name="track", estimator=estimator)
        adcs = ADCSSubsystem(
            state_machine=ADCSStateMachine(initial="track", modes=[mode])
        )
    else:
        adcs = ADCSSubsystem(estimator=estimator)
    geometry = SatelliteGeometry(4.0, np.eye(3))
    satellite = Satellite(geometry, adcs)
    state = State(
        AttitudeState(q, np.zeros(3)),
        OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461000.5),
    )
    solver = CoupledSolver(CoupledRK4Propagator(0.25), tf=0.25, progress=False)
    with pytest.raises(ValueError, match="estimate_residual_dipole.*magnetic_field"):
        if location == "fleet":
            simulate_constellation(
                [Satellite(geometry), satellite],
                Environment(),
                DynamicsConfig(),
                [state, state],
                solver,
                backend=backend,
            )
        else:
            simulate(
                satellite,
                Environment(),
                DynamicsConfig(),
                state,
                solver,
                backend=backend,
            )


@pytest.mark.parametrize(("backend", "module"), (("Python", "python"), ("C", "cpp"), ("Rust", "rust")))
def test_augmented_filter_predicts_commanded_dipole_without_magnetometer(
    backend: str, module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Commanded magnetic torque needs the field even without a residual dipole state."""
    # NOAA WMM2025 test row at 2025.0, 100 km, 0° N, 120° E. GCRF
    # conversion as in test_wmm_dipole_prediction_without_magnetometer.
    position = (-4920176.816, -4214020.967, 12098.944)
    field = 1e-9 * np.array([-7681.579, -6529.570, 37707.599])
    dipole = np.array([0.6, -0.3, 0.5])
    inertia = np.diag([0.12, 0.15, 0.18])
    dt = 0.001
    q = np.array([1.0, 0.0, 0.0, 0.0])
    predictor = AugmentedAttitudeMEKF(
        q, np.zeros(3), 1e-10 * np.eye(9), 0.0, estimate_external_torque=True
    )

    # Hold one command without installing a feedback law that needs a magnetometer.
    name = "coupled_rk4_propagator" if backend == "Python" else "_coupled_dynamics"
    kernel = import_module(f"GenADCS.backends.{module}.propagation.coupled_propagators.{name}")
    prepare = kernel._prepare

    def with_dipole(*args, **kwargs):
        runtime = prepare(*args, **kwargs)
        runtime.dipole_commands[:] = dipole
        return runtime

    monkeypatch.setattr(kernel, "_prepare", with_dipole)
    adcs = ADCSSubsystem(
        magnetorquers=[Magnetorquer((0.0, 0.0, 0.0), tuple(axis), 1.0) for axis in np.eye(3)],
        sensors=[],
        estimator=predictor,
        N=1,
    )
    result = simulate(
        Satellite(SatelliteGeometry(10.0, inertia), adcs),
        Environment(magnetic_field=WMM()),
        DynamicsConfig(forces=[], torques=[]),
        State(
            AttitudeState(q, np.zeros(3)),
            OrbitalState.from_cartesian(position, (-5200.0, 6100.0, 0.0), 2460676.5),
        ),
        CoupledSolver(CoupledRK4Propagator(dt), tf=dt, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(estimated_rate=True),
        onboard_inputs=OnboardInputs(orbit="ideal"),
    ).satellites["sat_000"]
    expected = dt * np.linalg.solve(inertia, np.cross(dipole, field))
    np.testing.assert_allclose(result.satellite_rate[-1], expected, rtol=0, atol=2e-12)
    np.testing.assert_allclose(result.estimated_rate[-1], expected, rtol=0, atol=2e-12)


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_dipole_state_leaves_the_sun_reference_alone_without_magnetometer(backend: str) -> None:
    """The field for the dipole torque must not replace the first sensor's reference."""
    identity, zero = np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)
    start = np.array([np.cos(0.05), np.sin(0.05), 0.0, 0.0])
    position = np.array([-6878137.0, 0.0, 0.0])
    environment = Environment(ephemeris=DE421(), magnetic_field=IGRF14())
    half = np.sqrt(0.5)
    # Sensor +Z on body +X, which sees the Sun on this side of the orbit.
    sun_sensor = FineSunSensor(
        zero, np.array([half, 0.0, half, 0.0]), identity,
        1e-6 * np.eye(2), np.zeros(2), np.array([1.5, 1.5]),
    )
    gyroscope = Gyroscope(zero, identity, identity, 10.0, 1e-8 * np.eye(3), zero)
    estimator = AugmentedAttitudeMEKF(
        start, zero, 1e-2 * np.eye(9), 1e-12, estimate_residual_dipole=True
    )
    result = simulate(
        Satellite(
            SatelliteGeometry(10.0, 0.1 * np.eye(3)),
            ADCSSubsystem(sensors=[sun_sensor, gyroscope], estimator=estimator),
        ),
        environment,
        DynamicsConfig(forces=[], torques=[]),
        State(
            AttitudeState(identity, zero),
            OrbitalState.from_cartesian(position, (0.0, -5383.0, 5383.0), 2461000.5),
        ),
        CoupledSolver(CoupledRK4Propagator(0.1), tf=5.0, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(estimated_attitude=True),
        onboard_inputs=OnboardInputs(orbit="ideal"),
    ).satellites["sat_000"]
    estimate = np.asarray(result.estimated_attitude[-1])
    # The Sun direction is observed, the angle about it is not. The body starts
    # 0.1 rad away and lies on the inertial axes, so compare in that frame.
    sun = np.asarray(environment.ephemeris.position_eci("sun", utc_jd_to_tdb_jd(2461000.5)))
    sun = sun / np.linalg.norm(sun)
    error = np.arccos(np.clip(sun @ quaternion_to_dcm(estimate) @ sun, -1.0, 1.0))
    assert error < 0.01
