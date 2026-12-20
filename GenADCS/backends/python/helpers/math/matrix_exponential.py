"""Matrix exponential and Van Loan discretization as Numba kernels.

The exponential is the scaling-and-squaring Pade(13) method of Higham (2005),
"The Scaling and Squaring Method for the Matrix Exponential Revisited",
SIAM J. Matrix Anal. Appl. 26(4), 1179-1193, doi:10.1137/04061101X.
The discretizations follow Van Loan (1978), "Computing Integrals Involving
the Matrix Exponential", IEEE Trans. Automatic Control 23(3), 395-404,
doi:10.1109/TAC.1978.1101743.

Van Loan discretization uses continuous noise intensity and dt in seconds.
See docs/source/CONVENTIONS.md.
"""

import numpy as np
from numba import njit

# Pade(13) numerator coefficients b_0..b_13 (Higham 2005, Table 2.3 / eq. 2.1).
_PADE13 = np.array(
    (
        64764752532480000.0,
        32382376266240000.0,
        7771770303897600.0,
        1187353796428800.0,
        129060195264000.0,
        10559470521600.0,
        670442572800.0,
        33522128640.0,
        1323241920.0,
        40840800.0,
        960960.0,
        16380.0,
        182.0,
        1.0,
    )
)
# theta_13: largest 1-norm for which unscaled Pade(13) meets double precision.
_THETA13 = 5.371920351148152


@njit(cache=True, nogil=True)
def matrix_exponential(matrix: np.ndarray) -> np.ndarray:
    r"""Return :math:`e^{A}` for a square real matrix.

    Uses scaling and squaring with the degree-13 diagonal Pade approximant
    (Higham 2005, Algorithm 2.3 without the lower-degree shortcuts).

    :param matrix: Square ``(n, n)`` matrix.
    :type matrix: np.ndarray
    :return: The ``(n, n)`` matrix exponential.
    :rtype: np.ndarray
    """
    n = matrix.shape[0]
    if matrix.shape[1] != n:
        raise ValueError("matrix must be square")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("matrix must be finite")
    identity = np.eye(n)
    if n == 0:
        return identity
    norm1 = 0.0
    for j in range(n):
        column = 0.0
        for i in range(n):
            column += abs(matrix[i, j])
        norm1 = max(norm1, column)
    squarings = 0
    if norm1 > _THETA13:
        squarings = int(np.ceil(np.log2(norm1 / _THETA13)))
    a = matrix / (2.0**squarings)
    b = _PADE13
    a2 = a @ a
    a4 = a2 @ a2
    a6 = a4 @ a2
    u = a @ (
        a6 @ (b[13] * a6 + b[11] * a4 + b[9] * a2)
        + b[7] * a6
        + b[5] * a4
        + b[3] * a2
        + b[1] * identity
    )
    v = (
        a6 @ (b[12] * a6 + b[10] * a4 + b[8] * a2)
        + b[6] * a6
        + b[4] * a4
        + b[2] * a2
        + b[0] * identity
    )
    # Numba types the solve result with layout 'A'. Copy it into a C array so
    # the squarings below multiply contiguous arrays (the copy '@' would make).
    result = np.empty((n, n))
    result[:, :] = np.linalg.solve(v - u, v + u)
    for _ in range(squarings):
        result = result @ result
    return result


@njit(cache=True, nogil=True)
def van_loan_discretize(
    transfer: np.ndarray, continuous_psd: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    r"""Discretize :math:`\dot x = F x + w`, :math:`E[w w^T] = Q_c\,\delta`.

    Builds :math:`M = [[-F, Q_c], [0, F^T]]\,\Delta t` and returns
    :math:`\Phi = (e^{M})_{22}^T` and :math:`Q_d = \Phi\,(e^{M})_{12}`
    (Van Loan 1978, Theorem 1).

    :return: ``(transition, discrete_psd)``.
    """
    n = transfer.shape[0]
    if transfer.shape[1] != n or continuous_psd.shape[0] != n or continuous_psd.shape[1] != n:
        raise ValueError("transfer and continuous_psd must be matching square matrices")
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and nonnegative")
    block = np.zeros((2 * n, 2 * n))
    block[:n, :n] = -transfer * dt
    block[:n, n:] = continuous_psd * dt
    block[n:, n:] = transfer.T * dt
    exponential = matrix_exponential(block)
    transition = exponential[n:, n:].T.copy()
    discrete = transition @ np.ascontiguousarray(exponential[:n, n:])
    return transition, 0.5 * (discrete + discrete.T)


@njit(cache=True, nogil=True)
def zero_order_hold_noise(
    transfer: np.ndarray, input_matrix: np.ndarray, input_covariance: np.ndarray, dt: float
) -> np.ndarray:
    r"""Covariance of a held input error: :math:`\Gamma Q_u \Gamma^T`.

    :math:`\Gamma = \int_0^{\Delta t} e^{F s} B\,ds` is the top-right block of
    :math:`\exp([[F, B], [0, 0]]\,\Delta t)` (Van Loan 1978).
    """
    n = transfer.shape[0]
    m = input_matrix.shape[1]
    if input_matrix.shape[0] != n or input_covariance.shape[0] != m or input_covariance.shape[1] != m:
        raise ValueError("input_matrix and input_covariance shapes do not match transfer")
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and nonnegative")
    if m == 0 or not np.any(input_covariance != 0.0):
        return np.zeros((n, n))
    block = np.zeros((n + m, n + m))
    block[:n, :n] = transfer * dt
    block[:n, n:] = input_matrix * dt
    gamma = matrix_exponential(block)[:n, n:].copy()
    result = gamma @ input_covariance @ gamma.T
    return 0.5 * (result + result.T)
