"""Python Sentman drag kernels and models against independent values.

Expected panel forces are printed by
``GenADCS/tests/conformance/dynamics/drag_model/generate_sentman_literals.py`` from
numerical quadrature of the drifting-Maxwellian fluxes: flat plate, normal
+z, area 2 m^2, density 1e-11 kg/m^3, 7600 m/s at the stated incidence in the
x-z plane, T_inf 900 K, T_wall 300 K, alpha 0.93, 16 amu.
"""

import math

import numpy as np
import pytest

from GenADCS.backends.python.dynamics.drag_model import (
    SentmanDragForceModel,
    SentmanDragTorqueModel,
    projected_area_drag_force,
    projected_area_drag_torque,
    sentman_drag_coefficients,
    sentman_drag_force,
    sentman_drag_torque,
    sentman_face_forces,
    sentman_reemission_ratio,
    sentman_speed_ratio,
)
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.atmosphere import AtmosphericModel
from GenADCS.backends.python.helpers.math.frames.frames import inertial_to_body
from GenADCS.backends.python.hardware.satellite_geometry import (
    SatelliteGeometry,
    SatellitePanel,
)

DEFAULTS = (900.0, 300.0, 0.93, 16.0)
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
NORMAL = np.array([[0.0, 0.0, 1.0]])
ARM = np.array([[0.3, -0.2, 0.5]])
AREA = np.array([2.0])
REFERENCE_FORCES = {
    0.0: (0.0, 0.0, -0.0013693593389751833),
    30.0: (-0.0005002162732258916, 0.0, -0.001053120595629143),
    60.0: (-0.0005002162734362537, 0.0, -0.000400556554747748),
    90.0: (-4.1469806579556264e-05, 0.0, -1.2029072995459008e-05),
}


def _velocity(angle_deg: float) -> np.ndarray:
    a = math.radians(angle_deg)
    return 7600.0 * np.array([math.sin(a), 0.0, math.cos(a)])


class ConstantAtmosphere(AtmosphericModel):
    @staticmethod
    def density(position_inertial_m: np.ndarray, epoch_jd: float) -> float:
        return 1e-11

    @staticmethod
    def velocity(
        position_inertial_m: np.ndarray,
        epoch_jd: float,
        angular_velocity_inertial_rad_s: np.ndarray | None = None,
    ) -> np.ndarray:
        return np.zeros(3)


@pytest.mark.parametrize("angle", sorted(REFERENCE_FORCES))
def test_panel_force_and_torque_match_quadrature_reference(angle: float) -> None:
    expected = np.array(REFERENCE_FORCES[angle])
    force = sentman_drag_force(_velocity(angle), IDENTITY, 1e-11, NORMAL, AREA, *DEFAULTS)
    torque = sentman_drag_torque(_velocity(angle), IDENTITY, 1e-11, NORMAL, ARM, AREA, *DEFAULTS)
    np.testing.assert_allclose(force, expected, rtol=1e-12, atol=1e-12 * np.linalg.norm(expected))
    expected_torque = np.cross(ARM[0], expected)
    np.testing.assert_allclose(torque, expected_torque, rtol=1e-12, atol=1e-12 * np.linalg.norm(expected_torque))


def test_coefficients_match_closed_forms() -> None:
    s = sentman_speed_ratio(7600.0, 900.0, 16.0)
    vre = sentman_reemission_ratio(7600.0, 300.0, 0.93, 16.0)
    assert s == pytest.approx(7600.0 / math.sqrt(2 * 1.380649e-23 * 900.0 / (16 * 1.66053906660e-27)), rel=1e-15)
    assert vre == pytest.approx(
        math.sqrt(0.5 * (1 + 0.93 * (4 * 1.380649e-23 * 300.0 / (16 * 1.66053906660e-27 * 7600.0**2) - 1))),
        rel=1e-15,
    )
    cd, cl = sentman_drag_coefficients(_velocity(0.0), NORMAL, *DEFAULTS)
    assert cd[0] == pytest.approx(2.0 + 1.0 / s**2 + math.sqrt(math.pi) * vre, rel=1e-14)
    assert cl[0] == 0.0
    cd, cl = sentman_drag_coefficients(np.array([7600.0, 0.0, 0.0]), NORMAL, *DEFAULTS)
    assert cd[0] == pytest.approx(1.0 / (s * math.sqrt(math.pi)), rel=1e-14)
    assert cl[0] == pytest.approx(0.5 / s**2 + 0.5 * vre / s, rel=1e-14)


def test_limits_and_zero_cases() -> None:
    ram = sentman_face_forces(_velocity(0.0), 1e-11, NORMAL, AREA, *DEFAULTS)[0]
    back = sentman_face_forces(_velocity(180.0), 1e-11, NORMAL, AREA, *DEFAULTS)[0]
    assert np.linalg.norm(back) < 1e-12 * np.linalg.norm(ram)
    np.testing.assert_array_equal(sentman_face_forces(_velocity(30.0), 0.0, NORMAL, AREA, *DEFAULTS), np.zeros((1, 3)))
    np.testing.assert_array_equal(sentman_face_forces(np.zeros(3), 1e-11, NORMAL, AREA, *DEFAULTS), np.zeros((1, 3)))
    floor = lambda t: sentman_drag_coefficients(np.array([7600.0, 0.0, 0.0]), NORMAL, t, 300.0, 0.93, 16.0)[0][0]
    assert floor(1500.0) / floor(600.0) == pytest.approx(math.sqrt(1500.0 / 600.0), rel=1e-14)


def test_cold_beam_equals_projected_area_with_cd_two() -> None:
    normals = np.array([[0.0, 0.0, 1.0], [0.6, 0.8, 0.0], [-1.0, 0.0, 0.0], [0.0, -0.8, 0.6]])
    arms = np.array([[0.1, 0.0, 0.2], [0.0, -0.3, 0.1], [0.2, 0.2, 0.0], [-0.1, 0.1, 0.3]])
    areas = np.array([0.5, 1.0, 0.25, 2.0])
    q = np.array([0.9, 0.2, -0.3, 0.25]) / np.linalg.norm([0.9, 0.2, -0.3, 0.25])
    velocity = np.array([3000.0, -5000.0, 4500.0])
    cold = (1e-12, 0.0, 1.0, 16.0)
    two = np.full(4, 2.0)
    np.testing.assert_allclose(
        sentman_drag_force(velocity, q, 1e-11, normals, areas, *cold),
        projected_area_drag_force(velocity, q, 1e-11, normals, areas, two), rtol=1e-13)
    np.testing.assert_allclose(
        sentman_drag_torque(velocity, q, 1e-11, normals, arms, areas, *cold),
        projected_area_drag_torque(velocity, q, 1e-11, normals, arms, areas, two), rtol=1e-13)


def _cube(center_of_mass=(0.0, 0.0, 0.0)) -> SatelliteGeometry:
    h = math.pi / 2
    faces = [((0.05, 0, 0), (0, h, 0)), ((-0.05, 0, 0), (0, -h, 0)),
             ((0, 0.05, 0), (-h, 0, 0)), ((0, -0.05, 0), (h, 0, 0)),
             ((0, 0, 0.05), (0, 0, 0)), ((0, 0, -0.05), (math.pi, 0, 0))]
    return SatelliteGeometry(mass=1.0, inertia=np.eye(3) * 0.01,
                             panels=[SatellitePanel(p, o, (0.1, 0.1)) for p, o in faces],
                             center_of_mass=center_of_mass)


def test_models_use_defaults_flow_and_offset_center_of_mass() -> None:
    env = Environment(atmosphere=ConstantAtmosphere())
    force_model = SentmanDragForceModel(_cube())
    assert (force_model.gas_temperature, force_model.wall_temperature,
            force_model.accommodation, force_model.molecular_mass_amu) == DEFAULTS
    position = np.array([7.0e6, 0.0, 0.0])
    velocity = np.array([1000.0, 7000.0, -2000.0])
    q = np.array([0.8, 0.1, 0.5, -0.3]) / np.linalg.norm([0.8, 0.1, 0.5, -0.3])
    force = force_model.evaluate(position, velocity, q, 2451545.0, env)
    np.testing.assert_allclose(force, sentman_drag_force(velocity, q, 1e-11, force_model.normals_b,
                                                         force_model.areas, *DEFAULTS))
    # A centred cube has no torque; moving the centre of mass by c gives -c x F_b.
    centred = SentmanDragTorqueModel(_cube()).evaluate(position, velocity, q, 2451545.0, env)
    assert np.linalg.norm(centred) < 1e-15 * np.linalg.norm(force)
    offset = np.array([0.01, -0.02, 0.03])
    shifted = SentmanDragTorqueModel(_cube(tuple(offset))).evaluate(position, velocity, q, 2451545.0, env)
    force_body = force_model.face_forces(inertial_to_body(velocity, q), 1e-11).sum(axis=0)
    np.testing.assert_allclose(shifted, -np.cross(offset, force_body), rtol=1e-12, atol=1e-22)


@pytest.mark.parametrize(
    "kwargs",
    ({"accommodation": 1.5}, {"accommodation": -0.1}, {"gas_temperature": 0.0},
     {"wall_temperature": -1.0}, {"molecular_mass_amu": 0.0}, {"gas_temperature": float("nan")}),
)
def test_invalid_parameters_are_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SentmanDragForceModel(_cube(), **kwargs)
    values = dict(zip(("gas_temperature", "wall_temperature", "accommodation", "molecular_mass_amu"), DEFAULTS))
    values.update(kwargs)
    with pytest.raises(ValueError):
        sentman_drag_coefficients(_velocity(0.0), NORMAL, *values.values())


def test_reemission_ratio_small_speed_and_invalid_speeds() -> None:
    small_speed = 0.5
    mass = 16.0 * 1.66053906660e-27
    expected = math.sqrt(
        0.5 * (1.0 + 0.93 * (4.0 * 1.380649e-23 * 300.0 / (mass * small_speed**2) - 1.0))
    )
    assert math.isclose(
        sentman_reemission_ratio(small_speed, 300.0, 0.93, 16.0),
        expected,
        rel_tol=1e-15,
    )
    for bad_speed in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            sentman_reemission_ratio(bad_speed, 300.0, 0.93, 16.0)
