"""Control recording flags for Numba, resolved from the field registry at import."""

from .field_specs import FIELD_SPECS

# Python evaluates and records the goal quaternion and rate together.
GOAL = FIELD_SPECS["goal_attitude"].python_bit
FEEDFORWARD_TORQUE = FIELD_SPECS["feedforward_torque"].python_bit
FEEDFORWARD_ATTITUDE = FIELD_SPECS["feedforward_attitude"].python_bit
FEEDFORWARD_RATE = FIELD_SPECS["feedforward_rate"].python_bit
REFERENCE_TORQUE = FIELD_SPECS["reference_torque"].python_bit
FIXED = GOAL | FEEDFORWARD_TORQUE | FEEDFORWARD_ATTITUDE | FEEDFORWARD_RATE | REFERENCE_TORQUE

# Command arrays have a separate width for each actuator family.
COMMANDED_WHEEL_TORQUE = FIELD_SPECS["commanded_wheel_torque"].python_bit
COMMANDED_MAGNETIC_DIPOLE = FIELD_SPECS["commanded_magnetic_dipole"].python_bit
