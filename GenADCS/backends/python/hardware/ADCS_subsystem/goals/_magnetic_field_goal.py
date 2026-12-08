"""Shared validation for the magnetic-field pointing goals."""

import math
from typing import Any

import numpy as np

from ._orbit_goal import OrbitGoal
from .goal import validate_reference_state

_FIELD_MODEL_ERROR = (
    "{name} requires environment.magnetic_field (IGRF14 or CHAOS8); pass the "
    "simulation runtime, whose magnetic_kind is 1 or 2"
)


class MagneticFieldGoal(OrbitGoal):
    """Base for goals that point along a direction built from the local field.

    ``reference`` needs a runtime carrying the field model the propagators
    prepare (``magnetic_kind``, ``magnetic_times``, ``magnetic_g``, ...).
    """

    def reference(
        self, state: np.ndarray, epoch_jd: float, runtime: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        epoch = float(epoch_jd)
        if not math.isfinite(epoch):
            raise ValueError("epoch_jd must be finite")
        if getattr(runtime, "magnetic_kind", 0) not in (1, 2):
            raise ValueError(_FIELD_MODEL_ERROR.format(name=type(self).__name__))
        return self.kernel(validate_reference_state(state), epoch, runtime, self._boresight)
