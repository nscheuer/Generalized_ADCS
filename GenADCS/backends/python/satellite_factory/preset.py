"""Container returned by the satellite presets."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.hardware import Satellite


@dataclass(slots=True)
class SatellitePreset:
    r"""A preset spacecraft, its disturbance torques and its payload boresight.

    GenADCS 0.2.2 presets returned a ``Satellite`` that carried its own
    disturbances and boresight. In 3.0 disturbance models belong to
    :class:`DynamicsConfig` and ``Satellite`` has no boresight, so a preset
    returns this container instead.

    :param satellite: The spacecraft hardware configuration.
    :type satellite: Satellite
    :param torques: Disturbance torque models for this spacecraft (gravity
        gradient, drag, SRP, and any residual dipole).
    :type torques: list[object]
    :param boresight: Payload boresight unit vector in the body frame.
    :type boresight: numpy.ndarray
    """

    satellite: Satellite
    torques: list[object] = field(default_factory=lambda: cast(list[object], []))
    boresight: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))

    def dynamics(self, forces: Sequence[object] = ()) -> DynamicsConfig:
        """Return a :class:`DynamicsConfig` with this preset's torques and ``forces``."""
        return DynamicsConfig(forces=list(forces), torques=list(self.torques))
