"""Sun-pointing reference goal."""

import math
from typing import Any

import numpy as np

from ._orbit_goal import OrbitGoal
from ._orbital_kernels import _sun
from .goal import validate_reference_state


class SunGoal(OrbitGoal):
    """Point the boresight (default body +Z) toward the Sun.

    With constrained roll, project the along-track direction (default) or
    the orbit normal onto the plane perpendicular to the Sun line to set +X.
    Select ``roll_reference="orbit_normal"`` at low solar beta angles.
    Near either pole of the chosen direction the roll can change rapidly.
    """

    kernel = staticmethod(_sun)
    roll_reference = "along_track"

    def __init__(
        self,
        boresight=None,
        constrain_roll: bool = False,
        *,
        roll_reference: str = "along_track",
    ) -> None:
        super().__init__(boresight, constrain_roll)
        if not isinstance(roll_reference, str):
            raise TypeError("roll_reference must be a string")
        if roll_reference not in ("along_track", "orbit_normal"):
            raise ValueError("roll_reference must be 'along_track' or 'orbit_normal'")
        if roll_reference == "orbit_normal" and not constrain_roll:
            raise ValueError("orbit_normal requires constrain_roll=True")
        self.roll_reference = roll_reference

    def reference(
        self, state: np.ndarray, epoch_jd: float, runtime: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        epoch = float(epoch_jd)
        if not math.isfinite(epoch):
            raise ValueError("epoch_jd must be finite")
        return self.kernel(
            validate_reference_state(state),
            epoch,
            runtime,
            self._boresight,
            self.constrain_roll,
            self.roll_reference == "orbit_normal",
        )


sungoal = SunGoal
