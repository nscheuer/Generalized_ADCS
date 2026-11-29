from dataclasses import dataclass


@dataclass(slots=True)
class PlanetaryBody:
    r"""Central planetary body constants.

    :param name: Name of the planetary body.
    :type name: str
    :param gravitational_parameter: Standard gravitational parameter $\mu = GM$ [m³/s²].
    :type gravitational_parameter: float
    :param reference_radius: Equatorial reference radius $R_{\mathrm{ref}}$ [m].
    :type reference_radius: float

    """
    name: str
    gravitational_parameter: float
    reference_radius: float
