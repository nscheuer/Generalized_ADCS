from .j_gravity_model import JGravityModel


class J6(JGravityModel):
    """Central gravity plus J6 by default, in m/s² for inertial positions in metres."""

    degree = 6
