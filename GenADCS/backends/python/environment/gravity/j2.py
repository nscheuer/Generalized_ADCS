from .j_gravity_model import JGravityModel


class J2(JGravityModel):
    """Central gravity plus J2 by default, in m/s² for inertial positions in metres."""

    degree = 2
