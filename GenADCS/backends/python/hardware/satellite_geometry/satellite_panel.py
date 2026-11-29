from dataclasses import dataclass


@dataclass(slots=True)
class SatellitePanel:
    r"""Flat surface panel used for aerodynamic and solar radiation pressure models.

    :param position: Panel center position in the body frame in meters.
    :type position: tuple[float, float, float]
    :param orientation: Outward unit normal vector in the body frame.
    :type orientation: tuple[float, float, float]
    :param dimensions: Panel width and height in meters.
    :type dimensions: tuple[float, float]
    :param eta_s: Specular reflectivity coefficient.
    :type eta_s: float
    :param eta_d: Diffuse reflectivity coefficient.
    :type eta_d: float
    :param eta_a: Absorptivity coefficient.
    :type eta_a: float
    :param cd: Aerodynamic drag coefficient.
    :type cd: float
    """

    position: tuple[float, float, float]
    orientation: tuple[float, float, float]
    dimensions: tuple[float, float]
    eta_s: float = 0.0
    eta_d: float = 0.0
    eta_a: float = 1.0
    cd: float = 2.2
