"""``magnetic_field_inertial_tesla`` checks its inputs on every backend.

The kernel indexes ``g[n, m]`` and ``h[n, m]`` for ``n, m <= nmax``. A negative
``nmax`` or arrays with fewer than ``nmax + 1`` rows or columns used to read
outside the arrays in the C++ and Python backends; all three backends now raise
``ValueError`` with the same message.

The accepted cases use an axial dipole, ``g[1, 0] = g10`` and nothing else,
whose field has a closed form: at radius ``r`` and colatitude ``theta`` from
the Earth-fixed z axis,

    B_r = 2 g10 (a / r)^3 cos(theta),  B_theta = g10 (a / r)^3 sin(theta),

so ``|B| = |g10| (a / r)^3 sqrt(1 + 3 cos^2(theta))`` with ``a = 6371.2 km``.
The magnitude does not depend on the frame the vector is returned in. The test
point lies on the inertial z axis, which is within 0.5 deg of the Earth-fixed
z axis at this epoch (precession since J2000), so ``|B| = 2 |g10| (a / r)^3``
to better than 1e-4.
"""

from typing import Any

import numpy as np
import pytest

EPOCH_JD = 2_461_000.5
POSITION = np.array([0.0, 0.0, 7.0e6])
G10_NT = -29_350.0
REFERENCE_RADIUS_M = 6_371_200.0
ON_AXIS_FIELD_T = 2.0 * abs(G10_NT) * 1.0e-9 * (REFERENCE_RADIUS_M / 7.0e6) ** 3


def _dipole(side: int) -> tuple[np.ndarray, np.ndarray]:
    g = np.zeros((side, side))
    g[1, 0] = G10_NT
    return g, np.zeros((side, side))


def test_exactly_sized_arrays_give_the_axial_dipole_field(magnetic_api: Any) -> None:
    g, h = _dipole(2)
    field = np.asarray(
        magnetic_api.magnetic_field_inertial_tesla(POSITION, EPOCH_JD, g, h, 1)
    )
    assert field.shape == (3,)
    assert 2.0e-5 < ON_AXIS_FIELD_T < 6.0e-5
    assert np.linalg.norm(field) == pytest.approx(ON_AXIS_FIELD_T, rel=1.0e-4)
    # g10 < 0: over the north pole the field points down, towards the Earth.
    assert field[2] < -0.99 * ON_AXIS_FIELD_T


@pytest.mark.parametrize("size", (0, 2, 4))
def test_position_must_have_three_entries(magnetic_api: Any, size: int) -> None:
    # The C++ binding rejects a wrong-sized Eigen vector during conversion.
    with pytest.raises((ValueError, TypeError)):
        magnetic_api.magnetic_field_inertial_tesla(
            np.ones(size), EPOCH_JD, *_dipole(2), 1
        )


def test_larger_arrays_than_nmax_needs_are_accepted(magnetic_api: Any) -> None:
    small = magnetic_api.magnetic_field_inertial_tesla(
        POSITION, EPOCH_JD, *_dipole(2), 1
    )
    large = magnetic_api.magnetic_field_inertial_tesla(
        POSITION, EPOCH_JD, *_dipole(14), 1
    )
    np.testing.assert_array_equal(np.asarray(large), np.asarray(small))


def test_degree_zero_has_no_field(magnetic_api: Any) -> None:
    field = magnetic_api.magnetic_field_inertial_tesla(
        POSITION, EPOCH_JD, np.zeros((1, 1)), np.zeros((1, 1)), 0
    )
    np.testing.assert_array_equal(np.asarray(field), np.zeros(3))


@pytest.mark.parametrize(
    ("g_shape", "h_shape", "nmax"),
    (
        ((2, 2), (2, 2), 13),
        ((2, 2), (2, 2), 2),
        ((0, 0), (0, 0), 1),
        ((0, 0), (0, 0), 0),
        ((14, 14), (2, 2), 13),
        ((2, 2), (14, 14), 13),
        ((14, 2), (14, 14), 13),
        ((14, 14), (2, 14), 13),
    ),
)
def test_arrays_too_small_for_nmax_are_rejected(
    magnetic_api: Any, g_shape: tuple[int, int], h_shape: tuple[int, int], nmax: int
) -> None:
    with pytest.raises(ValueError, match="coefficient arrays are too small"):
        magnetic_api.magnetic_field_inertial_tesla(
            POSITION, EPOCH_JD, np.zeros(g_shape), np.zeros(h_shape), nmax
        )


@pytest.mark.parametrize("nmax", (-1, -14))
def test_negative_nmax_is_rejected(magnetic_api: Any, nmax: int) -> None:
    g, h = _dipole(14)
    with pytest.raises(ValueError, match="nmax must be nonnegative"):
        magnetic_api.magnetic_field_inertial_tesla(POSITION, EPOCH_JD, g, h, nmax)


@pytest.mark.parametrize(
    ("position", "epoch_jd", "message"),
    (
        (np.array([np.nan, 0.0, 7.0e6]), EPOCH_JD, "position must be finite"),
        (np.array([0.0, np.inf, 7.0e6]), EPOCH_JD, "position must be finite"),
        (POSITION, float("nan"), "position and epoch must be finite"),
    ),
    ids=("nan_position", "inf_position", "nan_epoch"),
)
def test_non_finite_position_or_epoch_is_rejected(
    magnetic_api: Any, position: np.ndarray, epoch_jd: float, message: str
) -> None:
    g, h = _dipole(2)
    with pytest.raises(ValueError, match=f"^{message}$"):
        magnetic_api.magnetic_field_inertial_tesla(position, epoch_jd, g, h, 1)


@pytest.mark.parametrize("model", ("IGRF14", "WMM"))
def test_bundled_models_still_evaluate(magnetic_api: Any, model: str) -> None:
    """The models call the kernel without the entry checks; their output is unchanged in size."""
    field = np.asarray(getattr(magnetic_api, model)().field(POSITION, EPOCH_JD))
    assert field.shape == (3,)
    assert 2.0e-5 < np.linalg.norm(field) < 6.0e-5
