"""Sentman free-molecular drag force and torque wrappers."""
import numpy as np
from .._geometry import prepare_panels
from .._dynamics import (
    sentman_drag_coefficients,
    sentman_drag_force,
    sentman_drag_torque,
    sentman_face_forces,
    sentman_reemission_ratio,
    sentman_speed_ratio,
    validate_sentman_parameters,
)


class _SentmanDragBase:
    def __init__(self, geometry, gas_temperature=900.0, wall_temperature=300.0,
                 accommodation=0.93, molecular_mass_amu=16.0):
        (self.gas_temperature, self.wall_temperature, self.accommodation,
         self.molecular_mass_amu) = validate_sentman_parameters(
            float(gas_temperature), float(wall_temperature), float(accommodation),
            float(molecular_mass_amu))
        self.normals_b, self.arms_b, self.areas, _ = prepare_panels(geometry)

    def _parameters(self):
        return (self.gas_temperature, self.wall_temperature, self.accommodation,
                self.molecular_mass_amu)

    def speed_ratio(self, speed):
        return sentman_speed_ratio(float(speed), self.gas_temperature, self.molecular_mass_amu)

    def reemission_ratio(self, speed):
        return sentman_reemission_ratio(float(speed), self.wall_temperature,
                                        self.accommodation, self.molecular_mass_amu)

    def face_coefficients(self, velocity_b):
        return sentman_drag_coefficients(np.asarray(velocity_b, dtype=np.float64).reshape(3),
                                         self.normals_b, *self._parameters())

    def face_forces(self, velocity_b, density):
        return sentman_face_forces(np.asarray(velocity_b, dtype=np.float64).reshape(3),
                                   float(density), self.normals_b, self.areas, *self._parameters())

    @staticmethod
    def _flow(position_i, velocity_i, epoch_jd, environment):
        if environment.atmosphere is None:
            raise ValueError("drag requires environment.atmosphere")
        position_i = np.asarray(position_i, dtype=np.float64)
        density = environment.atmosphere.density(position_i, epoch_jd)
        atmosphere_velocity = environment.atmosphere.velocity(position_i, epoch_jd)
        return np.asarray(velocity_i, dtype=np.float64) - atmosphere_velocity, density


class SentmanDragForceModel(_SentmanDragBase):
    def evaluate(self, position_i, velocity_i, q_b_from_i, epoch_jd, environment):
        relative_velocity, density = self._flow(position_i, velocity_i, epoch_jd, environment)
        return sentman_drag_force(relative_velocity, np.asarray(q_b_from_i, dtype=np.float64), density,
                                  self.normals_b, self.areas, *self._parameters())


class SentmanDragTorqueModel(_SentmanDragBase):
    def evaluate(self, position_i, velocity_i, q_b_from_i, epoch_jd, environment):
        relative_velocity, density = self._flow(position_i, velocity_i, epoch_jd, environment)
        return sentman_drag_torque(relative_velocity, np.asarray(q_b_from_i, dtype=np.float64), density,
                                   self.normals_b, self.arms_b, self.areas, *self._parameters())

__all__ = ["SentmanDragForceModel", "SentmanDragTorqueModel", "sentman_drag_coefficients",
           "sentman_drag_force", "sentman_drag_torque", "sentman_face_forces",
           "sentman_reemission_ratio", "sentman_speed_ratio", "validate_sentman_parameters"]
