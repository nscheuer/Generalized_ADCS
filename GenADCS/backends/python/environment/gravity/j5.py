from .j_gravity_model import JGravityModel


class J5(JGravityModel):
    """Central gravity plus J5 by default, in m/s² for inertial positions in metres."""

    degree = 5
