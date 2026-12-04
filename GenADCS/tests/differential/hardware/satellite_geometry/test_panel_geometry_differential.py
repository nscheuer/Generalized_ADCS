"""Cross-backend analytical verification for SatellitePanel orientation, projected areas, drag, and SRP."""

from importlib import import_module
from typing import Any

import numpy as np


def _analytical_normal(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return Rz(yaw) @ Ry(pitch) @ Rx(roll) @ [0, 0, 1]."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx @ np.array([0.0, 0.0, 1.0])


def test_prepare_panels_normals_arms_areas_match_analytical_and_backends(
    geometry_backends: Any,
) -> None:
    panel_specs = [
        # (position, orientation (roll, pitch, yaw), dimensions, expected_normal)
        ((0.05, 0.0, 0.0), (0.0, np.pi / 2, 0.0), (0.1, 0.3), np.array([1.0, 0.0, 0.0])),
        ((-0.05, 0.0, 0.0), (0.0, -np.pi / 2, 0.0), (0.1, 0.3), np.array([-1.0, 0.0, 0.0])),
        ((0.0, 0.05, 0.0), (-np.pi / 2, 0.0, 0.0), (0.1, 0.3), np.array([0.0, 1.0, 0.0])),
        ((0.0, -0.05, 0.0), (np.pi / 2, 0.0, 0.0), (0.1, 0.3), np.array([0.0, -1.0, 0.0])),
        ((0.0, 0.0, 0.15), (0.0, 0.0, 0.0), (0.1, 0.1), np.array([0.0, 0.0, 1.0])),
        ((0.0, 0.0, -0.15), (np.pi, 0.0, 0.0), (0.1, 0.1), np.array([0.0, 0.0, -1.0])),
        ((0.2, -0.1, 0.3), (0.3, -0.5, 0.7), (0.4, 0.25), _analytical_normal(0.3, -0.5, 0.7)),
    ]
    com = np.array([0.01, -0.02, 0.03])
    expected_normals = np.array([spec[3] for spec in panel_specs])
    expected_arms = np.array([np.array(spec[0]) - com for spec in panel_specs])
    expected_areas = np.array([spec[2][0] * spec[2][1] for spec in panel_specs])

    for name, geo_api in geometry_backends.items():
        prepare_panels = import_module(f"GenADCS.backends.{name}.dynamics._geometry").prepare_panels
        panels = [
            geo_api.SatellitePanel(position=pos, orientation=ori, dimensions=dim)
            for pos, ori, dim, _ in panel_specs
        ]
        geometry = geo_api.SatelliteGeometry(
            mass=4.0,
            inertia=np.eye(3),
            panels=panels,
            center_of_mass=tuple(com),
        )
        normals, arms, areas, _ = prepare_panels(geometry)

        np.testing.assert_allclose(normals, expected_normals, rtol=1e-14, atol=1e-15, err_msg=name)
        np.testing.assert_allclose(arms, expected_arms, rtol=1e-14, atol=1e-15, err_msg=name)
        np.testing.assert_allclose(areas, expected_areas, rtol=1e-14, atol=1e-15, err_msg=name)


def test_projected_area_drag_and_srp_from_panels_match_analytical_across_backends(
    geometry_backends: Any,
) -> None:
    # 10x10x30 cm CubeSat with CoM offset so drag and SRP produce non-zero torque.
    panel_specs = [
        ((0.05, 0.0, 0.0), (0.0, np.pi / 2, 0.0), (0.1, 0.3), 0.2, 0.3, 0.5, 2.2),
        ((-0.05, 0.0, 0.0), (0.0, -np.pi / 2, 0.0), (0.1, 0.3), 0.1, 0.2, 0.7, 2.0),
        ((0.0, 0.05, 0.0), (-np.pi / 2, 0.0, 0.0), (0.1, 0.3), 0.3, 0.2, 0.5, 2.4),
        ((0.0, -0.05, 0.0), (np.pi / 2, 0.0, 0.0), (0.1, 0.3), 0.0, 0.4, 0.6, 2.1),
        ((0.0, 0.0, 0.15), (0.0, 0.0, 0.0), (0.1, 0.1), 0.5, 0.1, 0.4, 2.3),
        ((0.0, 0.0, -0.15), (np.pi, 0.0, 0.0), (0.1, 0.1), 0.0, 0.0, 1.0, 1.9),
    ]
    com = np.array([0.0, 0.0, 0.05])

    # Analytical projected area for oblique direction in +X/+Y quadrant (azimuth 30 deg).
    az = np.deg2rad(30.0)
    flow_dir = np.array([np.cos(az), np.sin(az), 0.0])
    expected_projected_area = 0.03 * np.cos(az) + 0.03 * np.sin(az)

    # Analytical drag reference (identity attitude, flow along +X/+Y oblique direction).
    speed = 7500.0
    velocity_i = speed * flow_dir
    q_identity = np.array([1.0, 0.0, 0.0, 0.0])
    density = 2.5e-11

    # Analytical SRP reference (1 AU along +X, identity attitude, full illumination).
    au_m = 149_597_870_700.0
    p_1au = 1361.0 / 299_792_458.0
    position_i = np.zeros(3)
    sun_i = np.array([au_m, 0.0, 0.0])
    illumination = 1.0

    # Analytical drag on +X (c = cos(az), A=0.03, cd=2.2) and +Y (c = sin(az), A=0.03, cd=2.4).
    f_drag_x = -0.5 * density * speed * 0.03 * 2.2 * np.cos(az) * velocity_i
    f_drag_y = -0.5 * density * speed * 0.03 * 2.4 * np.sin(az) * velocity_i
    expected_drag_force = f_drag_x + f_drag_y
    expected_drag_torque = (
        np.cross(np.array([0.05, 0.0, -0.05]), f_drag_x)
        + np.cross(np.array([0.0, 0.05, -0.05]), f_drag_y)
    )

    # Analytical SRP for Sun at +X: only +X face (c = 1.0, A=0.03, eta=(0.2, 0.3, 0.5)) is lit.
    # n_x = s_hat = [1, 0, 0], so F = -P * A * (eta_a + eta_d + 2*eta_s + 2/3*eta_d) * [1, 0, 0].
    srp_coeff = 0.5 + 0.3 + 2.0 * 0.2 + (2.0 / 3.0) * 0.3
    expected_srp_force = np.array([-p_1au * 0.03 * srp_coeff, 0.0, 0.0])
    expected_srp_torque = np.cross(np.array([0.05, 0.0, -0.05]), expected_srp_force)

    for name, geo_api in geometry_backends.items():
        prepare_panels = import_module(f"GenADCS.backends.{name}.dynamics._geometry").prepare_panels
        drag_mod = import_module(f"GenADCS.backends.{name}.dynamics.drag_model")
        srp_mod = import_module(f"GenADCS.backends.{name}.dynamics.srp_model")

        panels = [
            geo_api.SatellitePanel(pos, ori, dim, eta_s, eta_d, eta_a, cd)
            for pos, ori, dim, eta_s, eta_d, eta_a, cd in panel_specs
        ]
        geometry = geo_api.SatelliteGeometry(
            mass=4.0,
            inertia=np.eye(3),
            panels=panels,
            center_of_mass=tuple(com),
        )
        normals, arms, areas, coeffs = prepare_panels(geometry)

        projected_area = float(np.sum(areas * np.maximum(0.0, normals @ flow_dir)))
        np.testing.assert_allclose(projected_area, expected_projected_area, rtol=1e-14, atol=1e-15, err_msg=name)

        drag_force = drag_mod.projected_area_drag_force(
            velocity_i, q_identity, density, normals, areas, np.ascontiguousarray(coeffs[:, 0])
        )
        drag_torque = drag_mod.projected_area_drag_torque(
            velocity_i, q_identity, density, normals, arms, areas, np.ascontiguousarray(coeffs[:, 0])
        )
        np.testing.assert_allclose(drag_force, expected_drag_force, rtol=1e-12, atol=1e-18, err_msg=name)
        np.testing.assert_allclose(drag_torque, expected_drag_torque, rtol=1e-12, atol=1e-18, err_msg=name)

        srp_force = srp_mod.projected_area_srp_force(
            position_i, sun_i, q_identity, normals, areas, np.ascontiguousarray(coeffs[:, 1:4]), illumination
        )
        srp_torque = srp_mod.projected_area_srp_torque(
            position_i, sun_i, q_identity, normals, arms, areas, np.ascontiguousarray(coeffs[:, 1:4]), illumination
        )
        np.testing.assert_allclose(srp_force, expected_srp_force, rtol=1e-12, atol=1e-18, err_msg=name)
        np.testing.assert_allclose(srp_torque, expected_srp_torque, rtol=1e-12, atol=1e-18, err_msg=name)
