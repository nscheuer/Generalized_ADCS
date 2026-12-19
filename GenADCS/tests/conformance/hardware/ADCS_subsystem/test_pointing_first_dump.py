"""LP and QP allocation point first and dump momentum with what is left.

The reference adds a wheel torque and an opposite magnetorquer torque to the
command of a run without dumping, through NumPy pseudoinverses, and scales both
by the largest common factor that respects the limits.
"""

import numpy as np
import pytest

from GenADCS import (
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    Magnetorquer,
    OnboardInputs,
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
    HoganSchaubManagement,
    LPAllocator,
    QPAllocator,
    QuaternionPD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer

BACKENDS = ("Python", "C", "Rust")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ORIGIN = (0.0, 0.0, 0.0)
GAIN = 1e-3
WHEEL_AXES = {
    "one": np.array([[0.0, 0.6, 0.8]]),
    "two": np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]]),
    "three": np.eye(3),
}
MTQ_AXES = {
    "aligned": np.eye(3),
    # Their torques share one line only, so the dump system has rank one.
    "single": np.array([[0.6, 0.0, 0.8]]),
    "skewed": np.array([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.6, 0.8], [0.0, 0.0, 1.0]]),
}


def _first_command(
    backend: str,
    allocator: type[LPAllocator] | type[QPAllocator],
    wheels: np.ndarray,
    mtqs: np.ndarray,
    rate: np.ndarray,
    gain: float,
    dipole: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    momentum = np.array([0.008, -0.004, 0.006])[: len(wheels)]
    controller = AttitudeController(
        feedback=QuaternionPD(kp=0.01, kd=0.05),
        allocator=allocator(),
        desaturation=HoganSchaubManagement(gain=1e-12, target_momentum=0.001, mtq_gain=gain),
    )
    adcs = ADCSSubsystem(
        reaction_wheels=[ReactionWheel(ORIGIN, tuple(a), 1e-4, 1e-3, 0.05) for a in wheels],
        magnetorquers=[Magnetorquer(ORIGIN, tuple(a), dipole) for a in mtqs],
        sensors=[
            Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-30 * np.eye(3), np.zeros(3))
        ],
        N=1,
        state_machine=ADCSStateMachine(
            initial="hold",
            modes=[ADCSMode("hold", goal=QuaternionGoal(IDENTITY), controller=controller)],
        ),
    )
    state = State(
        AttitudeState(IDENTITY, rate),
        OrbitalState.from_cartesian(
            (6_900_000.0, 0.0, 0.0), (0.0, 5100.0, 5600.0), julian_date=2_461_000.5
        ),
        WheelMomentumState(wheel_momentum=momentum),
    )
    fields = (
        simulate(
            Satellite(SatelliteGeometry(4.0, np.diag([0.1, 0.09, 0.12])), adcs),
            Environment(magnetic_field=IGRF14()),
            DynamicsConfig(forces=[], torques=[]),
            state,
            CoupledSolver(CoupledRK4Propagator(0.1), tf=0.1, progress=False),
            backend=backend,
            resultsformat=ResultsFormat(
                N=1,
                commanded_wheel_torque=True,
                commanded_magnetic_dipole=True,
                magnetometer_reading=True,
            ),
            onboard_inputs=OnboardInputs(
                attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
            ),
        )
        .satellites["sat_000"]
        .fields
    )
    return (
        fields["commanded_wheel_torque"][0].reshape(-1),
        fields["commanded_magnetic_dipole"][0].reshape(-1),
        fields["magnetometer_reading"][0].reshape(3),
        momentum - 0.001,
    )


def _reference(
    u: np.ndarray,
    m: np.ndarray,
    field: np.ndarray,
    error: np.ndarray,
    wheels: np.ndarray,
    mtqs: np.ndarray,
    dipole: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the dump added to the pointing command ``(u, m)`` and its scale."""
    direction = field / np.linalg.norm(field)
    momentum = wheels.T @ error
    torque = -GAIN * (momentum - momentum @ direction * direction)
    du = -np.linalg.pinv(wheels.T) @ torque
    dm = np.linalg.pinv(np.cross(mtqs, field).T, rcond=1e-9) @ torque
    command, delta = np.concatenate((u, m)), np.concatenate((du, dm))
    limit = np.concatenate((np.full(len(u), 1e-3), np.full(len(m), dipole)))
    moving = delta != 0.0
    room = (np.sign(delta) * limit - command)[moving] / delta[moving]
    scale = float(np.clip(room.min(), 0.0, 1.0))
    return u + scale * du, m + scale * dm, scale


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("allocator", (LPAllocator, QPAllocator))
@pytest.mark.parametrize("wheels", WHEEL_AXES)
@pytest.mark.parametrize("mtqs", MTQ_AXES)
@pytest.mark.parametrize("dipole", (0.02, 50.0))
def test_dump_is_added_to_the_pointing_command(
    backend: str,
    allocator: type[LPAllocator] | type[QPAllocator],
    wheels: str,
    mtqs: str,
    dipole: float,
) -> None:
    w, t = WHEEL_AXES[wheels], MTQ_AXES[mtqs]
    rate = np.array([1e-5, -2e-5, 1.5e-5])
    u, m, field, error = _first_command(backend, allocator, w, t, rate, 0.0, dipole)
    du, dm, _, _ = _first_command(backend, allocator, w, t, rate, GAIN, dipole)
    expected_u, expected_m, scale = _reference(u, m, field, error, w, t, dipole)
    np.testing.assert_allclose(du, expected_u, atol=1e-12, rtol=1e-8)
    np.testing.assert_allclose(dm, expected_m, atol=1e-9, rtol=1e-8)
    assert np.all(np.abs(du) <= 1e-3) and np.all(np.abs(dm) <= dipole)
    if dipole == 50.0:
        assert scale == 1.0
    if wheels == "three" and mtqs != "single":
        before = w.T @ u + np.cross(t.T @ m, field)
        after = w.T @ du + np.cross(t.T @ dm, field)
        np.testing.assert_allclose(after, before, atol=1e-13, rtol=0)
        assert np.linalg.norm(du - u) > 1e-8


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("allocator", (LPAllocator, QPAllocator))
def test_saturated_pointing_command_is_left_alone(
    backend: str, allocator: type[LPAllocator] | type[QPAllocator]
) -> None:
    # Pointing uses the wheel's whole torque limit in the direction the dump
    # would need, so there is nothing left and the command must not change.
    w, t = WHEEL_AXES["one"], MTQ_AXES["aligned"]
    rate = -0.1 * w[0]
    u, m, field, error = _first_command(backend, allocator, w, t, rate, 0.0, 50.0)
    np.testing.assert_allclose(u, 1e-3, rtol=1e-6)
    assert _reference(u, m, field, error, w, t, 50.0)[2] < 1e-6
    du, dm, _, _ = _first_command(backend, allocator, w, t, rate, GAIN, 50.0)
    np.testing.assert_allclose(du, u, atol=1e-12, rtol=0)
    np.testing.assert_allclose(dm, m, atol=1e-6, rtol=0)
