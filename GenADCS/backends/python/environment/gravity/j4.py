from .j_gravity_model import JGravityModel


class J4(JGravityModel):
    """Central gravity plus J4 by default, in m/s² for inertial positions in metres."""

    degree = 4
