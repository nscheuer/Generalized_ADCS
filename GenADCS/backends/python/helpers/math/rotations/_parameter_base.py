"""Rodrigues and modified Rodrigues parameters are dimensionless.
See docs/source/CONVENTIONS.md.
"""

from typing import cast

import numpy as np

from ..vector import norm as _vector_norm
from .quaternion import Quaternion


class RotationParameter:
    __slots__ = ("_parameters",)

    def __init__(self, values: np.ndarray) -> None:
        parameters = np.asarray(values, dtype=np.float64)
        if parameters.shape != (3,) or not np.all(np.isfinite(parameters)):
            raise ValueError("rotation parameters must be a finite 3-vector")
        self._parameters = self._canonicalize(parameters)

    @classmethod
    def from_quaternion(cls, quaternion: Quaternion | np.ndarray) -> "RotationParameter":
        if not isinstance(quaternion, Quaternion):
            quaternion = Quaternion(quaternion)
        return cls(cls._from_hamilton(quaternion.hamilton_components))

    @classmethod
    def from_quaternion_array(cls, quaternion: np.ndarray) -> "RotationParameter":
        values = np.asarray(quaternion, dtype=np.float64)
        if values.shape != (4,) or not np.all(np.isfinite(values)) or not np.any(values):
            raise ValueError("quaternion must be a finite, nonzero 4-vector")
        return cls(cls._from_hamilton(values))

    @classmethod
    def from_axis_angle(cls, axis: np.ndarray, angle: float) -> "RotationParameter":
        return cls.from_quaternion(Quaternion.from_axis_angle(axis, angle))

    @classmethod
    def from_rotation_vector(cls, rotation_vector: np.ndarray) -> "RotationParameter":
        return cls.from_quaternion(Quaternion.from_rotation_vector(rotation_vector))

    @classmethod
    def from_dcm(cls, matrix: np.ndarray) -> "RotationParameter":
        return cls.from_quaternion(Quaternion.from_dcm(matrix))

    @classmethod
    def identity(cls) -> "RotationParameter":
        return cls(np.zeros(3))

    @property
    def components(self) -> np.ndarray:
        return self._parameters.copy()

    @property
    def hamilton_components(self) -> np.ndarray:
        return self._to_hamilton(self._parameters)

    @property
    def norm(self) -> float:
        return float(_vector_norm(self._parameters))

    def as_vector(self) -> np.ndarray:
        return self._parameters.copy()

    def to_quaternion(self) -> Quaternion:
        return Quaternion(self._to_hamilton(self._parameters))

    def to_dcm(self) -> np.ndarray:
        return self.to_quaternion().to_dcm()

    def rotate(self, vector_i: np.ndarray) -> np.ndarray:
        return self.to_quaternion().rotate(vector_i)

    def inertial_to_body(self, vector_i: np.ndarray) -> np.ndarray:
        return self.to_quaternion().inertial_to_body(vector_i)

    def body_to_inertial(self, vector_b: np.ndarray) -> np.ndarray:
        return self.to_quaternion().body_to_inertial(vector_b)

    def normalized(self) -> "RotationParameter":
        return type(self)(self._parameters)

    def conjugate(self) -> "RotationParameter":
        return type(self).from_quaternion(self.to_quaternion().conjugate())

    def inverse(self) -> "RotationParameter":
        return self.conjugate()

    def multiply(self, other: "RotationParameter") -> "RotationParameter":
        if not isinstance(cast(object, other), RotationParameter):
            raise TypeError("other must be a rotation parameter")
        return type(self).from_quaternion(self.to_quaternion() * other.to_quaternion())

    def relative_to(self, reference: "RotationParameter") -> "RotationParameter":
        if not isinstance(cast(object, reference), RotationParameter):
            raise TypeError("reference must be a rotation parameter")
        return type(self).from_quaternion(
            self.to_quaternion().relative_to(reference.to_quaternion())
        )

    def __mul__(self, other: "RotationParameter") -> "RotationParameter":
        return self.multiply(other)

    def __array__(self, dtype: np.dtype | None = None) -> np.ndarray:
        return np.asarray(self._parameters, dtype=dtype).copy()

    @classmethod
    def _canonicalize(cls, parameters: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @staticmethod
    def _from_hamilton(quaternion: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @staticmethod
    def _to_hamilton(parameters: np.ndarray) -> np.ndarray:
        raise NotImplementedError
