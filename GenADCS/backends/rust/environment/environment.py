"""Environment composition container used by the force and torque models."""


class Environment:
    """Container for the environment models of a simulation.

    ``j_gravity`` only supplies zonal coefficients (J2 to J6) to a
    ``ZonalForceModel``. Setting it has no effect on its own: zonal gravity is
    applied only by a ``ZonalForceModel(geometry, environment)`` in
    ``DynamicsConfig.forces``. ``simulate`` warns when it is set without one.
    """

    def __init__(self, planetary_body=None, atmosphere=None, magnetic_field=None,
                 j_gravity=None, ephemeris=None, star_catalogue=None):
        if planetary_body is None:
            from .planetary_body import Earth
            planetary_body = Earth()
        self.planetary_body = planetary_body
        self.atmosphere = atmosphere
        self.magnetic_field = magnetic_field
        self.j_gravity = j_gravity
        self.ephemeris = ephemeris
        self.star_catalogue = star_catalogue


__all__ = ["Environment"]
