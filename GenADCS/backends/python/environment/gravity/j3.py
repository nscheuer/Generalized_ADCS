from .j_gravity_model import JGravityModel


class J3(JGravityModel):
    """Central gravity plus J3 by default, in m/s² for inertial positions in metres."""

    degree = 3
