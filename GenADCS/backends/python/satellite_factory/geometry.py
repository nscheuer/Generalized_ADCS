"""Rectangular-box spacecraft geometry for the satellite factory."""

import numpy as np
from numpy.typing import ArrayLike

from GenADCS.backends.python.hardware.satellite_geometry import (
    SatelliteGeometry,
    SatellitePanel,
)

HALF_PI = np.pi / 2.0


def box_panels(
    dimensions: ArrayLike,
    eta_s: float = 0.5,
    eta_d: float = 0.2,
    eta_a: float = 0.3,
    cd: float = 2.2,
) -> list[SatellitePanel]:
    r"""Six outward panels of a rectangular box centred on the body origin.

    The faces sit at :math:`\pm a/2, \pm b/2, \pm c/2` for
    ``dimensions = (a, b, c)`` in metres, with areas :math:`bc`, :math:`ac`
    and :math:`ab`. The default optical and drag coefficients are GenADCS
    0.2.2's ``_box_geometry_faces`` values.

    :param dimensions: Box lengths along body x, y and z [m].
    :type dimensions: ArrayLike
    :param eta_s: Specular reflectivity of every face.
    :type eta_s: float
    :param eta_d: Diffuse reflectivity of every face.
    :type eta_d: float
    :param eta_a: Absorptivity of every face.
    :type eta_a: float
    :param cd: Drag coefficient of every face.
    :type cd: float
    :return: Panels in the order +X, -X, +Y, -Y, +Z, -Z.
    :rtype: list[SatellitePanel]
    """
    a, b, c = _lengths(dimensions)
    # Orientation is (roll, pitch, yaw) turning the panel +Z normal outward;
    # dimensions are the panel's local (x, y) extents after that turn.
    faces = (
        ((a / 2.0, 0.0, 0.0), (0.0, HALF_PI, 0.0), (c, b)),
        ((-a / 2.0, 0.0, 0.0), (0.0, -HALF_PI, 0.0), (c, b)),
        ((0.0, b / 2.0, 0.0), (-HALF_PI, 0.0, 0.0), (a, c)),
        ((0.0, -b / 2.0, 0.0), (HALF_PI, 0.0, 0.0), (a, c)),
        ((0.0, 0.0, c / 2.0), (0.0, 0.0, 0.0), (a, b)),
        ((0.0, 0.0, -c / 2.0), (np.pi, 0.0, 0.0), (a, b)),
    )
    return [
        SatellitePanel(position, orientation, size, eta_s=eta_s, eta_d=eta_d, eta_a=eta_a, cd=cd)
        for position, orientation, size in faces
    ]


def box_inertia(mass: float, dimensions: ArrayLike) -> np.ndarray:
    r"""Inertia of a uniform solid box about its centre [kg m^2].

    .. math::

        J = \frac{m}{12}\,\operatorname{diag}(b^2 + c^2,\; a^2 + c^2,\; a^2 + b^2)
    """
    a, b, c = _lengths(dimensions)
    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError("mass must be finite and positive")
    return mass / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])


def box_geometry(
    dimensions: ArrayLike,
    mass: float,
    inertia: ArrayLike | None = None,
    center_of_mass: ArrayLike = (0.0, 0.0, 0.0),
    eta_s: float = 0.5,
    eta_d: float = 0.2,
    eta_a: float = 0.3,
    cd: float = 2.2,
) -> SatelliteGeometry:
    r"""Build a :class:`SatelliteGeometry` for a rectangular box spacecraft.

    The six faces come from :func:`box_panels`. When ``inertia`` is omitted it
    is the uniform solid box :func:`box_inertia`; pass a measured tensor when
    one exists, as every preset does.

    :param dimensions: Box lengths along body x, y and z [m].
    :type dimensions: ArrayLike
    :param mass: Spacecraft mass [kg].
    :type mass: float
    :param inertia: 3x3 body inertia [kg m^2]; ``None`` uses the solid box.
    :type inertia: ArrayLike | None
    :param center_of_mass: Centre of mass in the body frame [m].
    :type center_of_mass: ArrayLike
    :return: Geometry with mass, inertia, centre of mass and six panels.
    :rtype: SatelliteGeometry
    """
    if inertia is None:
        inertia = box_inertia(mass, dimensions)
    # A preset can be perturbed in place without changing other spacecraft.
    inertia = np.array(inertia, dtype=float, copy=True)
    if inertia.shape != (3, 3):
        raise ValueError("inertia must be a 3x3 matrix")
    com = np.asarray(center_of_mass, dtype=float)
    if com.shape != (3,):
        raise ValueError("center_of_mass must be a 3-vector")
    return SatelliteGeometry(
        mass=float(mass),
        inertia=inertia,
        panels=box_panels(dimensions, eta_s, eta_d, eta_a, cd),
        center_of_mass=(float(com[0]), float(com[1]), float(com[2])),
    )


def sail_panels(
    total_area: float = 32.0,
    eta_s: float = 0.8,
    eta_d: float = 0.1,
    eta_a: float = 0.1,
    cd: float = 2.2,
) -> list[SatellitePanel]:
    r"""Two-sided square sail in the body x-y plane, as four quadrants per side.

    GenADCS 0.2.2 drew each quadrant as a triangle of area ``total_area / 4``
    with its centroid at :math:`2h/3` from the centre along a body axis, where
    :math:`h = \sqrt{A}/2`. 3.0 panels are rectangles, so each quadrant here is
    a square of the same area at the same centroid and normal; only area,
    normal and lever arm enter the drag and SRP models.
    """
    half_side = np.sqrt(total_area) / 2.0
    offset = 2.0 * half_side / 3.0
    side = np.sqrt(total_area / 4.0)
    centroids = (
        (offset, 0.0, 0.0),
        (0.0, offset, 0.0),
        (-offset, 0.0, 0.0),
        (0.0, -offset, 0.0),
    )
    return [
        SatellitePanel(centroid, orientation, (side, side), eta_s=eta_s, eta_d=eta_d, eta_a=eta_a, cd=cd)
        for orientation in ((0.0, 0.0, 0.0), (np.pi, 0.0, 0.0))
        for centroid in centroids
    ]


def _lengths(dimensions: ArrayLike) -> tuple[float, float, float]:
    lengths = np.asarray(dimensions, dtype=float)
    if lengths.shape != (3,) or not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("dimensions must be three finite positive lengths")
    return float(lengths[0]), float(lengths[1]), float(lengths[2])
