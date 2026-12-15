from .j_gravity_model import JGravityModel


class J2(JGravityModel):
    """Earth gravity in m/s² for inertial positions in metres, with only J2 enabled by default."""
    degree = 2
