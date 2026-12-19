"""Lovera and WisniewskiPD accept scalar, 3-vector and 3x3 gains on every backend.

A scalar gain ``k`` means ``k * I``, a 3-vector ``v`` means ``diag(v)`` and a
3x3 matrix is used as given. Each case below lists the gain as the user passes
it and the 3x3 matrix it stands for, written out by hand.

The expected command is derived here, not taken from a backend. With the
attitude ``q = [cos 30 deg, sin 30 deg, 0, 0]``, the goal ``[1, 0, 0, 0]`` and a
zero goal rate, the quaternion vector error is ``e_q = (-1/2, 0, 0)`` (the
convention fixed in ``test_quaternionpd.py``) and the rate error is the body
rate ``w``. The laws are

- Lovera: ``tau = -(eps^2 Kp e_q + eps Kd w)``, ``m = (B x tau) / |B|^2``;
  the magnetic torque ``m x B`` is ``tau`` minus its part along ``B``.
- WisniewskiPD: ``tau = -(Kp e_q + Kd w)``, ``m = (B / |B|) x tau``; the
  magnetic torque ``m x B`` is ``|B|`` times ``tau`` minus its part along ``B``.

With ``gyro_compensation``, Lovera adds ``w x (J w)`` to ``tau`` and WisniewskiPD
adds ``w x (J w) / |B|``.

``B`` is the magnetometer reading that the same run records at the first tick
(identity mounting, noise 1e-9 T).
"""

import numpy as np
import pytest
from numpy.typing import ArrayLike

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
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    Lovera,
    WisniewskiPD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer

DT = 0.5
MAX_DIPOLE = 10.0
EPSILON = 0.5
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
Q0 = np.array([np.sqrt(3.0) / 2.0, 0.5, 0.0, 0.0])
E_Q = np.array([-0.5, 0.0, 0.0])
RATE = np.array([0.01, -0.02, 0.015])
INERTIA = np.diag((0.08, 0.06, 0.03))

# (id, kp as passed, kd as passed, Kp matrix, Kd matrix)
GAIN_CASES = (
    (
        "scalar",
        3.0e-6,
        5.0e-4,
        [[3.0e-6, 0.0, 0.0], [0.0, 3.0e-6, 0.0], [0.0, 0.0, 3.0e-6]],
        [[5.0e-4, 0.0, 0.0], [0.0, 5.0e-4, 0.0], [0.0, 0.0, 5.0e-4]],
    ),
    (
        "vector_equal",
        [3.0e-6, 3.0e-6, 3.0e-6],
        (5.0e-4, 5.0e-4, 5.0e-4),
        [[3.0e-6, 0.0, 0.0], [0.0, 3.0e-6, 0.0], [0.0, 0.0, 3.0e-6]],
        [[5.0e-4, 0.0, 0.0], [0.0, 5.0e-4, 0.0], [0.0, 0.0, 5.0e-4]],
    ),
    (
        "matrix_equal",
        3.0e-6 * np.eye(3),
        5.0e-4 * np.eye(3),
        [[3.0e-6, 0.0, 0.0], [0.0, 3.0e-6, 0.0], [0.0, 0.0, 3.0e-6]],
        [[5.0e-4, 0.0, 0.0], [0.0, 5.0e-4, 0.0], [0.0, 0.0, 5.0e-4]],
    ),
    (
        "vector_unequal",
        np.array([2.0e-6, 3.0e-6, 5.0e-6]),
        [4.0e-4, 6.0e-4, 9.0e-4],
        [[2.0e-6, 0.0, 0.0], [0.0, 3.0e-6, 0.0], [0.0, 0.0, 5.0e-6]],
        [[4.0e-4, 0.0, 0.0], [0.0, 6.0e-4, 0.0], [0.0, 0.0, 9.0e-4]],
    ),
    (
        "matrix_diagonal",
        np.diag([2.0e-6, 3.0e-6, 5.0e-6]),
        [[4.0e-4, 0.0, 0.0], [0.0, 6.0e-4, 0.0], [0.0, 0.0, 9.0e-4]],
        [[2.0e-6, 0.0, 0.0], [0.0, 3.0e-6, 0.0], [0.0, 0.0, 5.0e-6]],
        [[4.0e-4, 0.0, 0.0], [0.0, 6.0e-4, 0.0], [0.0, 0.0, 9.0e-4]],
    ),
    (
        "directed_coupling",
        [[0.0, 0.0, 0.0], [-3e-6, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 5e-4], [0.0, 0.0, 0.0], [0.0, 0.0, -2e-4]],
        [[0.0, 0.0, 0.0], [-3e-6, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 5e-4], [0.0, 0.0, 0.0], [0.0, 0.0, -2e-4]],
    ),
    (
        "matrix_coupled",
        [[2.0e-6, 1.0e-6, 0.0], [1.0e-6, 3.0e-6, 0.5e-6], [0.0, 0.5e-6, 5.0e-6]],
        np.array(
            [[4.0e-4, 1.0e-4, 0.0], [1.0e-4, 6.0e-4, 2.0e-4], [0.0, 2.0e-4, 9.0e-4]]
        ),
        [[2.0e-6, 1.0e-6, 0.0], [1.0e-6, 3.0e-6, 0.5e-6], [0.0, 0.5e-6, 5.0e-6]],
        [[4.0e-4, 1.0e-4, 0.0], [1.0e-4, 6.0e-4, 2.0e-4], [0.0, 2.0e-4, 9.0e-4]],
    ),
)


def _first_tick(backend: str, controller: object) -> tuple[np.ndarray, np.ndarray]:
    """Run one control tick; return the recorded field reading and dipole command."""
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
            Magnetorquer((0.0, 0.0, 0.0), tuple(axis), MAX_DIPOLE) for axis in np.eye(3)
        ],
        sensors=[magnetometer],
        N=1,
        state_machine=ADCSStateMachine(
            initial="pointing",
            modes=[
                ADCSMode(
                    name="pointing",
                    goal=QuaternionGoal((1.0, 0.0, 0.0, 0.0)),
                    controller=controller,
                )
            ],
        ),
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=6.0, inertia=INERTIA, panels=[]),
        adcs=adcs,
    )
    environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    mu = environment.planetary_body.gravitational_parameter
    radius = 6_900_000.0
    speed = np.sqrt(mu / radius)
    state = State(
        attitude=AttitudeState(orientation=Q0, rates=RATE),
        orbit=OrbitalState.from_cartesian(
            position=(radius, 0.0, 0.0),
            velocity=(0.0, speed * np.cos(1.0), speed * np.sin(1.0)),
            julian_date=2_461_000.5,
        ),
    )
    sat = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=DT), tf=2.0 * DT, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(
            N=1, commanded_magnetic_dipole=True, magnetometer_reading=True
        ),
        onboard_inputs=OnboardInputs(attitude="ideal", angular_rate="ideal"),
    ).satellites["sat_000"]
    dipole = np.asarray(sat.commanded_magnetic_dipole, dtype=np.float64)
    field = np.asarray(sat.magnetometer_reading, dtype=np.float64).reshape(
        len(dipole), -1
    )
    return field[0, :3], dipole[0]


def _perpendicular(tau: np.ndarray, field: np.ndarray) -> np.ndarray:
    """``tau`` minus its component along ``field``."""
    return tau - field * (field @ tau) / (field @ field)


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("law", ("Lovera", "WisniewskiPD"))
@pytest.mark.parametrize("compensate", (False, True))
@pytest.mark.parametrize(
    ("kp", "kd", "kp_matrix", "kd_matrix"),
    [case[1:] for case in GAIN_CASES],
    ids=[case[0] for case in GAIN_CASES],
)
def test_gain_form_gives_hand_computed_command(
    backend: str,
    law: str,
    compensate: bool,
    kp: float | ArrayLike,
    kd: float | ArrayLike,
    kp_matrix: list[list[float]],
    kd_matrix: list[list[float]],
) -> None:
    if law == "Lovera":
        controller = Lovera(kp=kp, kd=kd, epsilon=EPSILON, gyro_compensation=compensate)
    else:
        controller = WisniewskiPD(kp=kp, kd=kd, gyro_compensation=compensate)
    field, dipole = _first_tick(backend, controller)

    b_norm = float(np.linalg.norm(field))
    assert 1.0e-5 < b_norm < 7.0e-5  # LEO field strength [T]
    kp_m = np.array(kp_matrix)
    kd_m = np.array(kd_matrix)
    gyroscopic = compensate * np.cross(RATE, INERTIA @ RATE)
    if law == "Lovera":
        tau = -(EPSILON**2 * (kp_m @ E_Q) + EPSILON * (kd_m @ RATE)) + gyroscopic
        expected_dipole = np.cross(field, tau) / b_norm**2
        expected_torque = _perpendicular(tau, field)
    else:
        tau = -((kp_m @ E_Q) + (kd_m @ RATE)) + gyroscopic / b_norm
        expected_dipole = np.cross(field / b_norm, tau)
        expected_torque = b_norm * _perpendicular(tau, field)

    assert np.max(np.abs(expected_dipole)) < 0.5 * MAX_DIPOLE  # not saturated
    assert np.linalg.norm(expected_dipole) > 1.0e-7
    np.testing.assert_allclose(dipole, expected_dipole, rtol=1e-9, atol=0.0)
    np.testing.assert_allclose(
        np.cross(dipole, field),
        expected_torque,
        rtol=1e-9,
        atol=1e-9 * np.linalg.norm(expected_torque),
    )


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("law", (Lovera, WisniewskiPD), ids=("Lovera", "WisniewskiPD"))
def test_equivalent_gain_forms_give_the_same_command(backend: str, law: type) -> None:
    scalar = _first_tick(backend, law(kp=3.0e-6, kd=5.0e-4))
    vector = _first_tick(backend, law(kp=[3.0e-6] * 3, kd=[5.0e-4] * 3))
    matrix = _first_tick(backend, law(kp=3.0e-6 * np.eye(3), kd=5.0e-4 * np.eye(3)))
    assert np.linalg.norm(scalar[1]) > 1.0e-7
    for field, dipole in (vector, matrix):
        np.testing.assert_array_equal(field, scalar[0])
        np.testing.assert_array_equal(dipole, scalar[1])


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("law", (Lovera, WisniewskiPD), ids=("Lovera", "WisniewskiPD"))
@pytest.mark.parametrize(
    "kp",
    ([1.0e-6, 2.0e-6], np.full((2, 2), 1.0e-6), np.full((3, 3, 1), 1.0e-6)),
    ids=("two_vector", "two_by_two", "three_dimensional"),
)
def test_gain_of_another_shape_is_rejected(backend: str, law: type, kp: object) -> None:
    """A gain that is not a scalar, 3-vector or 3x3 matrix is a ValueError.

    The Python controller classes reject it when they are built, so the same
    error is seen whichever backend then runs.
    """
    with pytest.raises(ValueError, match="kp must be a scalar, 3-vector, or 3x3"):
        _first_tick(backend, law(kp=kp, kd=5.0e-4))


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("law", (Lovera, WisniewskiPD))
def test_gain_edits_before_simulation_reach_the_first_command(backend: str, law: type) -> None:
    """A parameter sweep can assign kp and edit the original kd vector in place."""
    damping = np.zeros(3)
    controller = law(kp=1.0e-6, kd=damping)
    controller.kp = 4.0e-6
    damping[:] = (2.0e-4, 3.0e-4, 4.0e-4)
    field, dipole = _first_tick(backend, controller)
    torque = -(4.0e-6 * E_Q + damping * RATE)
    norm = np.linalg.norm(field)
    divisor = norm**2 if law is Lovera else norm
    np.testing.assert_allclose(dipole, np.cross(field, torque) / divisor, rtol=1e-9)


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("law", ("Lovera", "WisniewskiPD"))
@pytest.mark.parametrize("strength", [25e-6, 50e-6])
def test_gyroscopic_torque_projection_through_rate_goal(
    backend: str, law: str, strength: float
) -> None:
    """Exercise both magnetic laws using a known torque encoded in the rate reference."""
    from typing import cast

    from GenADCS import ReactionWheel, WheelMomentumState
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor import Sensor

    position = np.array([6_900_000.0, 0.0, 0.0])
    epoch = 2_461_000.5
    model = IGRF14()
    # Force a known first reading through the magnetometer's fixed bias.
    reading = np.array([0.0, 0.0, strength])
    bias = reading - model.field_inertial_tesla(position, epoch)
    sensor = Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-36 * np.eye(3), bias)
    rate = np.array([0.01, 0.02, 0.03])
    inertia = np.diag([0.02, 0.03, 0.04])
    wheel = ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-5, 1e-3, 0.01)
    if law == "Lovera":
        torque_per_rate = 1e-4
        baseline = np.array([0.08, -0.04, 0.0]) * (25e-6 / strength)
    else:
        torque_per_rate = 10.0 * strength
        baseline = np.array([0.2, -0.1, 0.0])

    def command(
        reference: np.ndarray,
        enabled: bool = False,
        momentum: float = 1e-4,
        limit: float = 1.0,
        dark: bool = False,
    ) -> np.ndarray:
        if law == "Lovera":
            # Keep epsilon * kd fixed so a scaled gyro term is detectable.
            controller = Lovera(kp=1e-6, kd=2e-4, epsilon=0.5, gyro_compensation=enabled)
        else:
            controller = WisniewskiPD(kp=1e-6, kd=10.0, gyro_compensation=enabled)
        active_sensor = sensor
        if dark:
            active_sensor = Magnetometer(
                np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-36 * np.eye(3), bias - reading
            )
        mode = ADCSMode(
            name="track", controller=controller, goal=QuaternionGoal(IDENTITY, reference)
        )
        adcs = ADCSSubsystem(
            reaction_wheels=[wheel],
            magnetorquers=[Magnetorquer((0.0, 0.0, 0.0), tuple(axis), limit) for axis in np.eye(3)],
            sensors=[cast(Sensor, active_sensor)],
            state_machine=ADCSStateMachine(initial="track", modes=[mode]),
        )
        state = State(
            AttitudeState(IDENTITY, rate),
            OrbitalState.from_cartesian(position, (0.0, 7500.0, 0.0), epoch),
            WheelMomentumState(wheel_momentum=[momentum]),
        )
        result = simulate(
            Satellite(SatelliteGeometry(mass=6.0, inertia=inertia), adcs),
            Environment(planetary_body=Earth(), magnetic_field=model),
            DynamicsConfig(forces=[], torques=[]),
            state,
            CoupledSolver(CoupledRK4Propagator(dt=DT), tf=DT, progress=False),
            backend=backend,
            resultsformat=ResultsFormat(
                N=1, magnetometer_reading=True, commanded_magnetic_dipole=True
            ),
            onboard_inputs=OnboardInputs(
                attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
            ),
        ).satellites["sat_000"]
        np.testing.assert_allclose(
            result.fields["magnetometer_reading"][0].reshape(3),
            0.0 if dark else reading,
            atol=1e-14,
        )
        return np.asarray(result.fields["commanded_magnetic_dipole"][0])

    # H = I w + h_wheel = (2, 6, 13) × 10^-4 N m s. The three components
    # of w × H are (26 - 18, 6 - 13, 6 - 4) micro N m.
    normal = command(np.zeros(3))
    np.testing.assert_allclose(normal, baseline, atol=1e-10, rtol=0.0)
    # With automatic compensation disabled, a shifted rate
    # goal supplies the exact extra request through their derivative gains.
    shifted = command(np.array([8e-6, -7e-6, 2e-6]) / torque_per_rate)
    delta = shifted - normal
    np.testing.assert_allclose(
        delta, np.array([0.28, 0.32, 0]) * 25e-6 / strength, atol=1e-10, rtol=0.0
    )
    np.testing.assert_allclose(np.cross(delta, reading), [8e-6, -7e-6, 0], atol=1e-14, rtol=0.0)

    compensated = command(np.zeros(3), enabled=True)
    np.testing.assert_allclose(compensated, shifted, atol=1e-10, rtol=0.0)
    stationary = command(np.zeros(3), enabled=True, momentum=0.0)
    np.testing.assert_allclose(
        stationary - baseline, np.array([6e-6, 6e-6, 0.0]) / strength, atol=1e-10, rtol=0
    )
    np.testing.assert_array_equal(command(np.zeros(3), enabled=True, dark=True), np.zeros(3))
    bounded = command(np.zeros(3), enabled=True, limit=0.05)
    np.testing.assert_allclose(bounded, np.clip(shifted, -0.05, 0.05), atol=1e-10, rtol=0)


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("name", ("Lovera", "WisniewskiPD"))
def test_gyro_compensation_settings(backend: str, name: str) -> None:
    from importlib import import_module

    codec = import_module("GenADCS.backends.shared.simulationresult.configuration.satellite_codec")

    cls = codec.resolve(backend, name)
    assert cls is not None
    assert cls(1.0, 1.0).gyro_compensation is False
    with pytest.raises(TypeError):
        cls(1.0, 1.0, gyro_compensation="False")
    enabled = cls(1.0, 1.0, gyro_compensation=True)
    ctx = codec._Context(backend)
    saved = codec.encode_value(enabled, ctx)
    assert codec.decode_value(saved, ctx).gyro_compensation is True
    saved["config"].pop("gyro_compensation")
    assert codec.decode_value(saved, ctx).gyro_compensation is False
