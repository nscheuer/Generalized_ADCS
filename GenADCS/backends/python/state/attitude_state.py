from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from GenADCS.backends.python.helpers.math.rotations.quaternion.quaternion import (
    Quaternion,
)


@dataclass(slots=True, eq=False)
class AttitudeState:
    r"""Spacecraft attitude state consisting of orientation quaternion and angular rates.

    :param orientation: Scalar-first Hamilton quaternion rotating inertial coordinates into body coordinates.
    :type orientation: Quaternion | np.ndarray
    :param rates: Body angular velocity vector in rad/s with shape ``(3,)``.
    :type rates: np.ndarray

    """

    orientation: Quaternion | np.ndarray
    rates: np.ndarray

    def __eq__(self, other: object) -> bool:
        # The generated dataclass __eq__ compares array fields with == and
        # returns an array, not a bool, on Python 3.13+.
        if not isinstance(other, AttitudeState):
            return NotImplemented
        return np.array_equal(
            _components(self.orientation), _components(other.orientation)
        ) and np.array_equal(np.asarray(self.rates), np.asarray(other.rates))

    __hash__ = None  # type: ignore[assignment]

    def __setattr__(self, name: str, value: Any) -> None:
        # Check on construction and on assignment, as the C++ and Rust states do.
        if name == "orientation":
            _components(value)
        elif name == "rates":
            rates = np.asarray(value, dtype=np.float64)
            if rates.shape != (3,) or not np.all(np.isfinite(rates)):
                raise ValueError("rates must be a finite 3-vector")
            value = np.ascontiguousarray(rates)
        object.__setattr__(self, name, value)

    @property
    def quaternion_array(self) -> np.ndarray:
        r"""Return the normalized Hamilton quaternion as a contiguous 4-element array.

        :return: Unit Hamilton quaternion ``[w, x, y, z]`` with shape ``(4,)``.
        :rtype: np.ndarray

        """
        quaternion = _components(self.orientation)
        return cast(np.ndarray, np.ascontiguousarray(quaternion / np.linalg.norm(quaternion)))


def _components(orientation: Any) -> np.ndarray:
    """Return the Hamilton components after checking they are finite and nonzero."""
    if isinstance(orientation, Quaternion) or hasattr(orientation, "hamilton_components"):
        components = cast(Any, orientation).hamilton_components
        quaternion: np.ndarray = np.asarray(components, dtype=np.float64)
    else:
        quaternion = np.asarray(orientation, dtype=np.float64)
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise ValueError("orientation must resolve to a finite Hamilton quaternion")
    if not np.any(quaternion):
        raise ValueError("orientation quaternion must be finite and nonzero")
    return quaternion
