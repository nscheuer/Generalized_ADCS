"""Box geometry of the satellite factory against closed forms and 0.2.2's face lists.

Expected values are worked by hand: the solid-cuboid inertia
J = m/12 diag(b^2 + c^2, a^2 + c^2, a^2 + b^2), and the face areas, centroids
and normals that GenADCS 0.2.2 wrote out literally in
``ADCS/satellite_factory/satellites/create_cubesats.py``.
"""

import numpy as np
import pytest

from GenADCS import SatelliteGeometry
from GenADCS.backends.python.dynamics._geometry import prepare_panels
from GenADCS.backends.python.satellite_factory import box_geometry, box_inertia, box_panels
from GenADCS.backends.python.satellite_factory.geometry import sail_panels

# (normal, centroid, area) for a box (a, b, c), as 0.2.2 _box_geometry_faces
# (create_cubesats.py:58-73) lists them: +X, -X, +Y, -Y, +Z, -Z.


def _faces_022(a: float, b: float, c: float) -> list[tuple[list[float], list[float], float]]:
    return [
        ([1, 0, 0], [a / 2, 0, 0], b * c),
        ([-1, 0, 0], [-a / 2, 0, 0], b * c),
        ([0, 1, 0], [0, b / 2, 0], a * c),
        ([0, -1, 0], [0, -b / 2, 0], a * c),
        ([0, 0, 1], [0, 0, c / 2], a * b),
        ([0, 0, -1], [0, 0, -c / 2], a * b),
    ]


def _assert_faces(geometry: SatelliteGeometry, expected: list) -> None:
    normals, arms, areas, coefficients = prepare_panels(geometry)
    com = np.asarray(geometry.center_of_mass)
    for i, (normal, centroid, area) in enumerate(expected):
        np.testing.assert_allclose(normals[i], normal, atol=1e-15)
        np.testing.assert_allclose(arms[i], np.asarray(centroid) - com, atol=1e-15)
        assert areas[i] == pytest.approx(area, rel=1e-14)


def test_solid_box_inertia_matches_closed_form() -> None:
    # m = 4 kg, (a, b, c) = (0.1, 0.2, 0.3) m: 4/12 * (0.04 + 0.09) etc.
    expected = np.diag([4 / 12 * 0.13, 4 / 12 * 0.10, 4 / 12 * 0.05])
    np.testing.assert_allclose(box_inertia(4.0, (0.1, 0.2, 0.3)), expected, rtol=1e-14)
    geometry = box_geometry((0.1, 0.2, 0.3), 4.0)
    np.testing.assert_allclose(geometry.inertia, expected, rtol=1e-14)
    assert geometry.mass == 4.0


def test_cube_inertia_is_three_fifths_of_a_thin_shell() -> None:
    # Solid cube: m s^2 / 6. A thin shell of six plates of mass m/6 has, about
    # z, two end plates at (m/6) s^2/6 each and four side plates at
    # (m/6)(s^2/12 + s^2/4) each: 5 m s^2 / 18. The ratio is 3/5.
    m, s = 2.0, 0.1
    inertia = box_inertia(m, (s, s, s))
    np.testing.assert_allclose(inertia, np.eye(3) * m * s * s / 6, rtol=1e-14)
    assert inertia[0, 0] == pytest.approx(3.0 / 5.0 * 5.0 * m * s * s / 18.0, rel=1e-14)


def test_given_inertia_and_com_are_kept() -> None:
    J = np.array([[1.0, 0.1, 0.0], [0.1, 2.0, 0.0], [0.0, 0.0, 3.0]])
    geometry = box_geometry((0.1, 0.1, 0.3), 4.0, J, (0.0, 0.0, 0.05))
    np.testing.assert_array_equal(geometry.inertia, J)
    assert geometry.center_of_mass == (0.0, 0.0, 0.05)
    # Lever arms are measured from the centre of mass.
    _assert_faces(geometry, _faces_022(0.1, 0.1, 0.3))


def test_faces_match_022_box_and_optics() -> None:
    geometry = box_geometry((0.1, 0.2, 0.3), 4.0)
    _assert_faces(geometry, _faces_022(0.1, 0.2, 0.3))
    # 0.2.2 create_cubesats.py:62-65: eta_s 0.5, eta_d 0.2, eta_a 0.3, CD 2.2.
    for panel in geometry.panels:
        assert (panel.eta_s, panel.eta_d, panel.eta_a, panel.cd) == (0.5, 0.2, 0.3, 2.2)


def test_beavercube_and_rax_faces_match_022_literal_lists() -> None:
    # create_cubesats.py:457-462 (BeaverCube 2): areas 0.1*0.3 at +-0.05 on X/Y,
    # 0.1*0.1 at +-0.15 on Z. create_cubesats.py:373-378 (RAX): 0.1*0.34 at
    # +-0.05 on X/Y and 0.1*0.1 at +-0.17 on Z.
    beaver = [
        ([1, 0, 0], [0.05, 0, 0], 0.03), ([-1, 0, 0], [-0.05, 0, 0], 0.03),
        ([0, 1, 0], [0, 0.05, 0], 0.03), ([0, -1, 0], [0, -0.05, 0], 0.03),
        ([0, 0, 1], [0, 0, 0.15], 0.01), ([0, 0, -1], [0, 0, -0.15], 0.01),
    ]
    rax = [
        ([1, 0, 0], [0.05, 0, 0], 0.034), ([-1, 0, 0], [-0.05, 0, 0], 0.034),
        ([0, 1, 0], [0, 0.05, 0], 0.034), ([0, -1, 0], [0, -0.05, 0], 0.034),
        ([0, 0, 1], [0, 0, 0.17], 0.01), ([0, 0, -1], [0, 0, -0.17], 0.01),
    ]
    _assert_faces(box_geometry((0.1, 0.1, 0.3), 4.0), beaver)
    _assert_faces(box_geometry((0.1, 0.1, 0.34), 2.8), rax)


def test_sail_area_centroids_and_optics() -> None:
    # 0.2.2 create_cubesats.py:94-110: 32 m^2 two-sided sail, four quadrants per
    # side at 2/3 of the half side, sqrt(32)/2 = 2.8284 m, from the centre.
    panels = sail_panels()
    geometry = SatelliteGeometry(1.0, np.eye(3), panels)
    normals, arms, areas, _ = prepare_panels(geometry)
    assert len(panels) == 8
    up = normals[:, 2] > 0.0
    assert areas[up].sum() == pytest.approx(32.0, rel=1e-14)
    assert areas[~up].sum() == pytest.approx(32.0, rel=1e-14)
    offset = 2.0 * np.sqrt(32.0) / 2.0 / 3.0
    np.testing.assert_allclose(np.sort(np.linalg.norm(arms, axis=1)), np.full(8, offset), rtol=1e-14)
    np.testing.assert_allclose(np.abs(normals[:, 2]), 1.0, atol=1e-15)
    for panel in panels:
        assert (panel.eta_s, panel.eta_d, panel.eta_a) == (0.8, 0.1, 0.1)


@pytest.mark.parametrize("dimensions", [(0.1, 0.1), (0.1, -0.1, 0.3), (0.1, np.inf, 0.3)])
def test_bad_dimensions_are_rejected(dimensions: tuple) -> None:
    with pytest.raises(ValueError, match="dimensions"):
        box_panels(dimensions)


def test_bad_mass_and_inertia_are_rejected() -> None:
    with pytest.raises(ValueError, match="mass"):
        box_inertia(0.0, (0.1, 0.1, 0.1))
    with pytest.raises(ValueError, match="inertia"):
        box_geometry((0.1, 0.1, 0.1), 1.0, np.eye(2))
