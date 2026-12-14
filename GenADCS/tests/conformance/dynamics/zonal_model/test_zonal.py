from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest


def test_zonal_force_reduces_to_central_gravity_with_zero_coefficients(dynamics_api: Any) -> None:
    position = np.array([7e6, -2e6, 1e6])
    mass = 10.0
    mu = 3.986004418e14
    coefficients = np.zeros(5)
    radius = np.linalg.norm(position)
    expected = -mu * mass * position / radius**3

    force = dynamics_api.zonal_gravity_force(
        position, mass, 0.0, mu, 6_378_137.0, coefficients
    )
    np.testing.assert_allclose(force, expected, rtol=1e-12, atol=1e-14)


def test_zonal_force_scales_linearly_with_mass(dynamics_api: Any) -> None:
    args = (
        np.array([7e6, 0.0, 0.0]),
        0.0,
        3.986004418e14,
        6_378_137.0,
        np.array(
            [1.08262668e-3, -2.5324105e-6, -1.6198976e-6, -2.2729608e-7, 5.406812e-7]
        ),
    )
    one = dynamics_api.zonal_gravity_force(args[0], 1.0, *args[1:])
    two = dynamics_api.zonal_gravity_force(args[0], 2.0, *args[1:])
    np.testing.assert_allclose(two, 2.0 * one, rtol=1e-12, atol=1e-14)
    assert one[0] < 0.0


def test_zonal_force_rejects_body_centre_singularity(dynamics_api: Any) -> None:
    with pytest.raises(ValueError, match="body's centre"):
        dynamics_api.zonal_gravity_force(
            np.zeros(3),
            10.0,
            0.0,
            3.986004418e14,
            6_378_137.0,
            np.zeros(5),
        )


@pytest.mark.parametrize("gravity_backend", ("python", "cpp", "rust"))
def test_reference_radius_follows_coefficient_source_before_degree_selection(
    dynamics_api: Any, gravity_backend: str
) -> None:
    gravity = import_module(f"GenADCS.backends.{gravity_backend}.environment.gravity")
    geometry = SimpleNamespace(mass=1.0)
    mu, body_radius, egm_radius = 3.986004415e14, 6_379_137.0, 6_378_136.3
    body = SimpleNamespace(gravitational_parameter=mu, reference_radius=body_radius)
    r, j2 = 7.0e6, 1.082626173852222e-3
    position = np.array([r, 0.0, 0.0])
    mixed = np.array([j2, -2.7e-6, 0.0, 0.0, 0.0])
    defaults = gravity.JGravityModel().zonal_coefficients

    for field, radius in (
        (None, egm_radius),
        (gravity.J2(), egm_radius),
        (gravity.JGravityModel((2, 3)), egm_radius),
        (gravity.JGravityModel((2, 3), defaults), body_radius),
        (gravity.JGravityModel((2, 3), mixed), body_radius),
        (gravity.JGravityModel((2,), mixed), body_radius),
    ):
        environment = SimpleNamespace(planetary_body=body, j_gravity=field)
        # On the equator J3 has no x component. Selecting it must leave J2
        # unchanged even if J2 is the only value matching the bundled field.
        expected = -mu / r**2 * (1.0 + 1.5 * j2 * (radius / r) ** 2)
        for degrees in ((2,), (2, 3)):
            model = dynamics_api.ZonalForceModel(geometry, environment, degrees)
            assert model.reference_radius == radius
            force = model.evaluate(position)
            assert force[0] == pytest.approx(expected, rel=0.0, abs=1e-13)
            runtime_force = dynamics_api.zonal_gravity_force(
                position, 1.0, 0.0, mu, body_radius,
                model.coefficients_for_radius(body_radius),
            )
            np.testing.assert_allclose(runtime_force, force, rtol=1e-13, atol=1e-14)
