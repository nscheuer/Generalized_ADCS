from dataclasses import dataclass, field
from typing import cast

from .satellite_panel import SatellitePanel


@dataclass(slots=True)
class SatelliteGeometry:
    r"""Satellite structural geometry and mass properties.

    :param mass: Total spacecraft mass in kilograms.
    :type mass: float
    :param inertia: Total 3x3 inertia tensor about the spacecraft center of mass in body axes, in :math:`\text{kg}\cdot\text{m}^2`.
    :type inertia: object
    :param panels: Surface panels used for aerodynamic and SRP force/torque models.
    :type panels: list[SatellitePanel]
    :param center_of_mass: Center of mass offset in the body frame in meters.
    :type center_of_mass: tuple[float, float, float]
    """

    mass: float
    inertia: object
    panels: list[SatellitePanel] = field(
        default_factory=lambda: cast(list[SatellitePanel], [])
    )
    center_of_mass: tuple[float, float, float] = (0.0, 0.0, 0.0)
