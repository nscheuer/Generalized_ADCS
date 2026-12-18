"""Component-wise conditioning for gyros and magnetometers in sensor axes."""

import numpy as np
from numba import njit

from GenADCS.backends.shared import _runtime_spec as codes

from .censored_measurement import truncated_gaussian_moments
from .innovation import innovation_solve

AS_REPORTED = codes.SATURATION_AS_REPORTED
DISCARD = codes.SATURATION_DISCARD
CENSORED = codes.SATURATION_CENSORED
INFLATE = codes.SATURATION_INFLATE


@njit(cache=True, nogil=True)
def _conditional(
    residual: np.ndarray, innovation: np.ndarray, accepted: np.ndarray, axis: int
) -> tuple[float, float]:
    """Condition a latent axis on all in-range and previously processed readings."""
    variance = innovation[axis, axis]
    indices = np.flatnonzero(accepted)
    n = indices.size
    if n == 0:
        return 0.0, variance
    submatrix = np.empty((n, n))
    column = np.empty((n, 1))
    for j in range(n):
        column[j, 0] = innovation[indices[j], axis]
        for k in range(n):
            submatrix[j, k] = innovation[indices[j], indices[k]]
    weights, ok = innovation_solve(submatrix, column)
    if not ok:
        return 0.0, 0.0
    offset = 0.0
    for j in range(n):
        offset += weights[j, 0] * residual[indices[j]]
        variance -= weights[j, 0] * column[j, 0]
    return offset, variance


@njit(cache=True, nogil=True)
def condition_saturated(
    residual: np.ndarray,
    innovation: np.ndarray,
    noise: np.ndarray,
    observed: np.ndarray,
    limit: float,
    policy: int,
    inflation: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return effective residual, R and retained axes for a three-channel update.

    Work in raw instrument coordinates. The innovation includes measurement
    noise and all estimated bias uncertainty. At a rail the noisy, biased
    signal lies on one side of the threshold. Match its first two conditional
    moments with an equivalent scalar observation. For multiple rails use
    successive Gaussian moment approximations in sensor x, y, z order.
    """
    effective = residual.copy()
    covariance = noise.copy()
    keep = np.ones(3, dtype=np.bool_)
    if policy == AS_REPORTED or not limit > 0.0:
        return effective, covariance, keep
    if policy == INFLATE:
        scale = np.sqrt(inflation)
        for i in range(3):
            if abs(observed[i]) >= limit:
                covariance[i, :] *= scale
                covariance[:, i] *= scale
        return effective, covariance, keep
    keep = np.abs(observed) < limit
    if policy == CENSORED:
        joint = innovation.copy()
        for i in range(3):
            if keep[i]:
                continue
            offset, variance = _conditional(effective, joint, keep, i)
            if not variance > 0.0:
                continue
            sign = 1.0 if observed[i] > 0.0 else -1.0
            # If the onboard range differs, condition on its modeled bound.
            bound = sign * (residual[i] - offset) + (limit - abs(observed[i]))
            shift, spread = truncated_gaussian_moments(0.0, variance, bound)
            reduction = 1.0 - spread / variance
            if reduction <= 1e-14:
                continue
            extra = variance * (1.0 / reduction - 1.0)
            effective[i] = offset + sign * shift / reduction
            covariance[i, i] += extra
            joint[i, i] += extra
            keep[i] = True
    for i in range(3):
        if not keep[i]:
            # The caller zeros the corresponding measurement sensitivities.
            # Unit variance keeps the unused slot independent and nonsingular.
            covariance[i, :] = 0.0
            covariance[:, i] = 0.0
            covariance[i, i] = 1.0
            effective[i] = 0.0
    return effective, covariance, keep
