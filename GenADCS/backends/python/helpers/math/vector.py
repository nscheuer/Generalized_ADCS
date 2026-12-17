"""For vectors in the same frame, skew(a) times b is the cross product a x b.
See docs/source/CONVENTIONS.md.
"""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    r"""Compute the 3D cross product ``a x b``.

    :param a: First 3D vector.
    :type a: np.ndarray
    :param b: Second 3D vector.
    :type b: np.ndarray

    :return: Cross product ``a x b``.
    :rtype: np.ndarray
    """
    return np.array(
        (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )
    )


@njit(cache=True, nogil=True)
def norm(vector: np.ndarray) -> float:
    r"""Compute the Euclidean (L2) norm of a vector.

    :param vector: Input 1D array.
    :type vector: np.ndarray

    :return: Euclidean norm ``||vector||_2``.
    :rtype: float
    """
    # A scalar loop handles strided views without Numba's np.dot contiguity
    # performance warning or an implicit copy.
    squared = 0.0
    for index in range(vector.size):
        squared += vector[index] * vector[index]
    return np.sqrt(squared)


@njit(cache=True, nogil=True)
def normalize(vector: np.ndarray) -> np.ndarray:
    r"""Normalize a vector, returning a zero vector if the norm is zero.

    :param vector: Input 1D array.
    :type vector: np.ndarray

    :return: Unit vector or zero vector if ``||vector|| == 0``.
    :rtype: np.ndarray
    """
    magnitude = norm(vector)
    if magnitude == 0.0:
        return np.zeros_like(vector)
    return vector / magnitude


@njit(cache=True, nogil=True)
def unit(vector: np.ndarray) -> np.ndarray:
    r"""Normalize a nonzero vector, raising ``ValueError`` if its norm is zero.

    :param vector: Nonzero 1D array.
    :type vector: np.ndarray

    :return: Unit vector ``vector / ||vector||``.
    :rtype: np.ndarray
    """
    magnitude = norm(vector)
    if magnitude == 0.0:
        raise ValueError("cannot normalize a zero vector")
    return vector / magnitude


@njit(cache=True, nogil=True)
def skew(vector: np.ndarray) -> np.ndarray:
    r"""Construct the 3x3 skew-symmetric matrix ``[v]_x`` of a 3D vector.

    :param vector: 3D vector ``[x, y, z]``.
    :type vector: np.ndarray

    :return: 3x3 skew-symmetric matrix.
    :rtype: np.ndarray
    """
    return np.array(
        (
            (0.0, -vector[2], vector[1]),
            (vector[2], 0.0, -vector[0]),
            (-vector[1], vector[0], 0.0),
        )
    )


@njit(cache=True, nogil=True)
def saturate_vector(vector: np.ndarray, limit: float) -> np.ndarray:
    r"""Clamp each component of a vector to symmetric limits ``[-limit, limit]``.

    :param vector: Input vector.
    :type vector: np.ndarray
    :param limit: Symmetric saturation bound.
    :type limit: float

    :return: Component-wise clamped vector.
    :rtype: np.ndarray
    """
    return np.minimum(np.maximum(vector, -limit), limit)
