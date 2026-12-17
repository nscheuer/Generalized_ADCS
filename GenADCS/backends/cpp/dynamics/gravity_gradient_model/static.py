"""Central-field gravity-gradient torque for a fixed inertia tensor."""

import numpy as np

from GenADCS.backends.cpp.dynamics._dynamics import static_gravity_gradient_torque
from GenADCS.backends.shared.validation import symmetric_geometry_inertia


class StaticGravityGradientModel:
    def __init__(self, geometry):
        self.inertia_b = symmetric_geometry_inertia(geometry.inertia)

    def evaluate(self, position_i, q_b_from_i, environment):
        return static_gravity_gradient_torque(
            np.asarray(position_i, dtype=np.float64),
            np.asarray(q_b_from_i, dtype=np.float64), self.inertia_b,
            float(environment.planetary_body.gravitational_parameter),
        )
