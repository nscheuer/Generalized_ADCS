"""Wheel and magnetorquer axes are unit vectors and limits are checked on every backend.

Expected values are derived here, not taken from another backend:

- Unit axis: ``(3, 0, 4)`` has length 5, so its unit axis is ``(0.6, 0, 0.8)``.
- Wheel precession: total inertia ``diag(I, I, I3)``, one wheel on z with
  momentum ``h``, body rate ``(w0, 0, 0)`` and no torques. With
  ``H = J w + a h`` and ``w_z = 0``, Euler's equation gives
  ``dw_x/dt = -(h / I) w_y`` and ``dw_y/dt = (h / I) w_x``, so
  ``w(t) = w0 (cos(h t / I), sin(h t / I), 0)`` and ``h`` stays constant. The
  length of the vector used to give the wheel's direction must not change this.
- Closed loop: the controller and the plant must use the same unit axes, so a
  wheel slew with every axis doubled is the same run. Doubling is exact in
  floating point (``(2, 0, 0) / 2 = (1, 0, 0)``), so the histories must be
  identical.
- Magnetorquer work: only the magnetic torque changes the rotational kinetic
  energy ``T = w^T J w / 2``, ``dT/dt = w . (m x B)``, where
  ``m = sum_i a_i u_i`` uses the unit axes ``a_i`` and the recorded commands
  ``u_i`` with ``|u_i| <= max_dipole``.
"""

from importlib import import_module
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
    Magnetorquer,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    BDot,
    L2Allocator,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer

BACKENDS = ("Python", "C", "Rust")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
TRANSVERSE = 0.1
MOMENTUM = 0.01
RATE = 0.05
WHEEL_ERROR = "reaction wheel orientation must be a nonzero finite vector"
MTQ_ERROR = "magnetorquer orientation must be a nonzero finite vector"


def _wheel(**changes: Any) -> ReactionWheel:
    values: dict[str, Any] = {
        "position": (0.0, 0.0, 0.0),
        "orientation": (0.0, 0.0, 1.0),
        "rotational_inertia": 1e-3,
        "max_torque": 1e-2,
        "max_momentum": 0.05,
    }
    values.update(changes)
    return ReactionWheel(**values)


def _run(backend: str, adcs: ADCSSubsystem, tf: float, dt: float, **record: bool) -> Any:
    satellite = Satellite(
        SatelliteGeometry(4.0, np.diag((TRANSVERSE, TRANSVERSE, 0.12)), panels=[]),
        adcs=adcs,
    )
    environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    radius = 6_900_000.0
    speed = np.sqrt(environment.planetary_body.gravitational_parameter / radius)
    wheels = len(adcs.reaction_wheels)
    state = State(
        AttitudeState(IDENTITY, (RATE, 0.0, 0.0) if wheels else (0.06, -0.05, 0.04)),
        OrbitalState.from_cartesian(
            (radius, 0.0, 0.0),
            (0.0, speed * np.cos(1.0), speed * np.sin(1.0)),
            2_461_000.5,
        ),
        WheelMomentumState(wheel_momentum=[MOMENTUM] * wheels),
    )
    return simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=dt), tf=tf, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(
            N=1, satellite_rate=True, satellite_wheel_momenta=bool(wheels), **record
        ),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    ).satellites["sat_000"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("length", (1.0, 2.0, 0.25))
def test_wheel_axis_length_does_not_change_the_precession(backend: str, length: float) -> None:
    tf, dt = 20.0, 0.05
    sat = _run(
        backend,
        ADCSSubsystem(reaction_wheels=[_wheel(orientation=(0.0, 0.0, length))]),
        tf,
        dt,
    )
    rate = np.asarray(sat.satellite_rate, dtype=np.float64)
    time = dt * np.arange(rate.shape[0])
    angle = MOMENTUM / TRANSVERSE * time
    expected = RATE * np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
    assert time[-1] == pytest.approx(tf)
    np.testing.assert_allclose(rate, expected, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(
        np.asarray(sat.satellite_wheel_momenta, dtype=np.float64)[:, 0],
        MOMENTUM,
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_wheel_axis_length_does_not_change_a_controlled_slew(backend: str) -> None:
    def slew(length: float) -> tuple[np.ndarray, np.ndarray]:
        controller = AttitudeController(
            feedback=MRPFeedbackLinearized(kp=0.01, kd=0.2),
            feedforward=Passthrough(),
            allocator=L2Allocator(),
        )
        target = (np.cos(np.pi / 8), 0.0, 0.0, np.sin(np.pi / 8))
        adcs = ADCSSubsystem(
            reaction_wheels=[
                _wheel(orientation=tuple(length * axis), max_torque=1e-3) for axis in np.eye(3)
            ],
            N=1,
            state_machine=ADCSStateMachine(
                initial="slew",
                modes=[ADCSMode("slew", goal=QuaternionGoal(target), controller=controller)],
            ),
        )
        sat = _run(backend, adcs, 20.0, 0.1)
        return (
            np.asarray(sat.satellite_rate, dtype=np.float64),
            np.asarray(sat.satellite_wheel_momenta, dtype=np.float64),
        )

    rate, momentum = slew(1.0)
    doubled_rate, doubled_momentum = slew(2.0)
    # The controller acts: the wheels take up momentum and the body turns.
    assert np.abs(momentum - MOMENTUM).max() > 1e-3
    assert np.abs(rate[-1] - rate[0]).max() > 1e-3
    np.testing.assert_array_equal(doubled_rate, rate)
    np.testing.assert_array_equal(doubled_momentum, momentum)


@pytest.mark.parametrize("backend", BACKENDS)
def test_magnetorquer_axis_length_does_not_change_the_dipole(backend: str) -> None:
    """Saturated B-dot with axes of length 2: the work done matches unit axes."""
    gain, dt, tf, max_dipole = 3.0e5, 0.5, 60.0, 0.3
    inertia = np.diag((TRANSVERSE, TRANSVERSE, 0.12))
    magnetometer = Magnetometer(
        position=np.zeros(3),
        orientation=IDENTITY,
        misalignment=IDENTITY,
        saturation_value=1.0,
        noise=1e-18 * np.eye(3),
        bias=np.zeros(3),
    )
    adcs = ADCSSubsystem(
        magnetorquers=[
            Magnetorquer((0.0, 0.0, 0.0), tuple(2.0 * axis), max_dipole) for axis in np.eye(3)
        ],
        sensors=[magnetometer],
        controller=BDot(gain=gain),
        N=1,
    )
    sat = _run(
        backend, adcs, tf, dt, commanded_magnetic_dipole=True, magnetometer_reading=True
    )
    rate = np.asarray(sat.satellite_rate, dtype=np.float64)
    command = np.asarray(sat.commanded_magnetic_dipole, dtype=np.float64)
    field = np.asarray(sat.magnetometer_reading, dtype=np.float64).reshape(len(rate), -1)[:, :3]

    # B-dot law on unit axes, clipped at the dipole limit.
    expected = np.clip(-gain * np.diff(field, axis=0) / dt, -max_dipole, max_dipole)
    np.testing.assert_allclose(command[1:], expected, rtol=1e-9, atol=1e-12)
    saturated = np.abs(command) == max_dipole
    assert saturated.any() and not saturated.all()

    # Work-energy: the command of row k acts over [t_k, t_k+1] (trapezoid rule).
    power_start = np.einsum("ij,ij->i", rate[:-1], np.cross(command[:-1], field[:-1]))
    power_end = np.einsum("ij,ij->i", rate[1:], np.cross(command[:-1], field[1:]))
    work = 0.5 * dt * np.sum(power_start + power_end)
    energy = 0.5 * np.einsum("ij,jk,ik->i", rate, inertia, rate)
    assert energy[-1] < 0.95 * energy[0]
    assert energy[-1] - energy[0] == pytest.approx(work, rel=0.02)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "axis", ((0.0, 0.0, 0.0), (0.0, float("nan"), 1.0), (float("inf"), 0.0, 0.0))
)
def test_zero_or_non_finite_axis_is_rejected(backend: str, axis: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match=r"^ReactionWheel\[0\]\.orientation must be a nonzero"):
        _run(backend, ADCSSubsystem(reaction_wheels=[_wheel(orientation=axis)]), 1.0, 0.5)
    torquer = Magnetorquer((0.0, 0.0, 0.0), axis, 0.2)
    with pytest.raises(ValueError, match=r"^Magnetorquer\[0\]\.orientation must be a nonzero"):
        _run(backend, ADCSSubsystem(magnetorquers=[torquer]), 1.0, 0.5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_wheel_misalignment_is_not_silently_ignored(backend: str) -> None:
    wheel = _wheel()
    wheel.misalignment = (0.0, -0.001, 0.0)
    adcs = ADCSSubsystem(reaction_wheels=[_wheel(), wheel])
    with pytest.raises(NotImplementedError, match=r"ReactionWheel\[1\].*misalignment.*orientation"):
        _run(backend, adcs, 1.0, 0.5)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("offset", ((0.0, 0.0, float("nan")), (1.0, 0.0, 0.0, 0.0)))
def test_wheel_misalignment_requires_three_finite_angles(
    backend: str, offset: tuple[float, ...]
) -> None:
    adcs = ADCSSubsystem(reaction_wheels=[_wheel(misalignment=offset)])
    with pytest.raises(ValueError, match=r"ReactionWheel\[0\].*misalignment"):
        _run(backend, adcs, 1.0, 0.5)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("rotational_inertia", -1e-3, r"^ReactionWheel\[0\]\.rotational_inertia must be finite"),
        ("max_torque", float("nan"), r"^ReactionWheel\[0\]\.max_torque must be finite"),
        ("max_torque", -0.1, r"^ReactionWheel\[0\]\.max_torque must be finite"),
        ("max_momentum", 0.0, r"^ReactionWheel\[0\]\.max_momentum must be finite"),
        # Rotor inertia above J_zz = 0.12 leaves no bus inertia about z.
        ("rotational_inertia", 0.2, "inertia excluding wheel rotors must be positive definite"),
    ),
)
def test_wheel_changed_to_an_invalid_value_is_rejected_by_simulate(
    backend: str, field: str, value: float, message: str
) -> None:
    wheel = _wheel()
    setattr(wheel, field, value)
    with pytest.raises(ValueError, match=message):
        _run(backend, ADCSSubsystem(reaction_wheels=[wheel]), 1.0, 0.5)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("value", (-1.0, 0.0, float("nan"), float("inf")))
def test_magnetorquer_changed_to_an_invalid_limit_is_rejected_by_simulate(
    backend: str, value: float
) -> None:
    torquer = Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.2)
    torquer.max_dipole = value
    with pytest.raises(ValueError, match="max_dipole must be finite and positive"):
        _run(backend, ADCSSubsystem(magnetorquers=[torquer]), 1.0, 0.5)


def _actuator_module(adcs_api: ModuleType, name: str) -> ModuleType:
    return import_module(f"{adcs_api.__name__}.actuators.{name}")


def test_axis_functions_return_the_unit_axis(adcs_api: ModuleType) -> None:
    wheel_axis = _actuator_module(adcs_api, "reaction_wheel").reaction_wheel_axis
    torquer_axis = _actuator_module(adcs_api, "magnetorquer").magnetorquer_axis
    np.testing.assert_allclose(wheel_axis((3.0, 0.0, 4.0)), (0.6, 0.0, 0.8), rtol=0.0, atol=1e-16)
    np.testing.assert_allclose(
        torquer_axis((0.0, -3.0, 4.0)), (0.0, -0.6, 0.8), rtol=0.0, atol=1e-16
    )
    np.testing.assert_array_equal(wheel_axis((0.0, 1.0, 0.0)), (0.0, 1.0, 0.0))
    for axis in ((0.0, 0.0, 0.0), (0.0, float("nan"), 1.0), (float("inf"), 0.0, 0.0)):
        with pytest.raises(ValueError, match=WHEEL_ERROR):
            wheel_axis(axis)
        with pytest.raises(ValueError, match=MTQ_ERROR):
            torquer_axis(axis)


@pytest.mark.parametrize("value", (0.0, -1.0, float("nan"), float("inf")))
def test_constructors_reject_invalid_limits(adcs_api: ModuleType, value: float) -> None:
    valid = {"rotational_inertia": 0.04, "max_torque": 0.2, "max_momentum": 5.0}
    assert adcs_api.ReactionWheel((0, 0, 0), (0, 0, 1), **valid).max_momentum == 5.0
    for field in valid:
        with pytest.raises(ValueError, match=f"^{field} must be finite and positive$"):
            adcs_api.ReactionWheel((0, 0, 0), (0, 0, 1), **{**valid, field: value})
    assert adcs_api.Magnetorquer((0, 0, 0), (0, 0, 1), 0.2).max_dipole == 0.2
    with pytest.raises(ValueError, match="^max_dipole must be finite and positive$"):
        adcs_api.Magnetorquer((0, 0, 0), (0, 0, 1), value)
