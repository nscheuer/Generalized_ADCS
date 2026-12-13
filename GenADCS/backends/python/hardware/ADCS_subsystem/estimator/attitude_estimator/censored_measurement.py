"""Moments of a clipped (censored) scalar measurement for Kalman updates.

A sensor that clips its output does not measure the quantity it clips: a
reading at a limit says only that the quantity is at or beyond that limit.
These kernels replace the predicted reading, its variance and its slope by the
moments of the clipped reading under a Gaussian prediction, as in the Tobit
Kalman filter (Allik, Miller, Piovoso and Zurakowski, IEEE Trans. Control
Systems Technology 24(1), 2016) extended to two limits and to a cut-off that
acts before the sensor noise.

The limits are arguments, so any saturating scalar channel can use these
kernels. The attitude filters use them for the coarse Sun sensor only.

``non_detection_moments`` covers the fully censored case, where the sensor
returned no reading at all: the quantity is known only to lie at or beyond a
limit. The sequential UKF and SRUKF can use it for a silent fine Sun or fine
Earth sensor (a negative-information, or non-detection, update).
"""

import math

import numpy as np
from numba import njit

# Outside this many standard deviations a limit has probability below 1e-16,
# so the clipped and unclipped moments are equal in double precision.
EXACT_SIGMAS = 8.5

# The returned noise variance is kept above this fraction of the sensor noise
# variance, so a surely clipped reading does not make the innovation singular.
NOISE_FLOOR = 1e-6

# A reading more than this many noise standard deviations above the cut-off
# and the floor is taken to be unclipped there.
UNCLIPPED_SIGMAS = 5.0

# A missing reading that the prediction put more than this many standard
# deviations away is taken as evidence against the prediction.
SURPRISE_SIGMAS = 3.0

# Above this many standard deviations the hazard of the normal distribution
# is taken from its continued fraction, which does not cancel.
_HAZARD_SERIES_SIGMAS = 3.0
_HAZARD_SERIES_TERMS = 80

_INV_SQRT_2 = 0.7071067811865476
_INV_SQRT_2PI = 0.3989422804014327

# Positive nodes and weights of the 16-point Gauss-Legendre rule on [-1, 1].
_GAUSS_NODES = np.array(
    [
        0.09501250983763744,
        0.2816035507792589,
        0.45801677765722737,
        0.6178762444026438,
        0.755404408355003,
        0.8656312023878318,
        0.9445750230732326,
        0.9894009349916499,
    ]
)
_GAUSS_WEIGHTS = np.array(
    [
        0.1894506104550685,
        0.18260341504492358,
        0.16915651939500254,
        0.14959598881657674,
        0.12462897125553388,
        0.09515851168249279,
        0.062253523938647894,
        0.027152459411754096,
    ]
)


@njit(cache=True, nogil=True)
def censored_gaussian_moments(
    mean: float, variance: float, lower: float, upper: float
) -> tuple[float, float, float, float, float]:
    """Moments of ``clip(u, lower, upper)`` for ``u ~ N(mean, variance)``.

    Returns ``(expected, variance, p_unclipped, p_low, p_high)``. A limit may
    be infinite.
    """
    if not variance > 0.0:
        if mean < lower:
            return lower, 0.0, 0.0, 1.0, 0.0
        if mean > upper:
            return upper, 0.0, 0.0, 0.0, 1.0
        return mean, 0.0, 1.0, 0.0, 0.0
    s = math.sqrt(variance)
    a = (lower - mean) / s
    b = (upper - mean) / s
    p_low = 0.5 * math.erfc(-a * _INV_SQRT_2)
    p_high = 0.5 * math.erfc(b * _INV_SQRT_2)
    if a > 0.0:
        # Both limits above the mean: difference of upper tails.
        p_un = 0.5 * math.erfc(a * _INV_SQRT_2) - p_high
    else:
        p_un = 0.5 * math.erfc(-b * _INV_SQRT_2) - p_low
    p_un = min(max(p_un, 0.0), 1.0)
    pdf_a = _INV_SQRT_2PI * math.exp(-0.5 * a * a)
    pdf_b = _INV_SQRT_2PI * math.exp(-0.5 * b * b)
    a_pdf = a * pdf_a if pdf_a > 0.0 else 0.0
    b_pdf = b * pdf_b if pdf_b > 0.0 else 0.0

    expected = mean * p_un + s * (pdf_a - pdf_b)
    if p_low > 0.0:
        expected += lower * p_low
    if p_high > 0.0:
        expected += upper * p_high

    # Second moment about the expected value, one region at a time.
    shift = mean - expected
    spread = (
        variance * (p_un + a_pdf - b_pdf)
        + 2.0 * shift * s * (pdf_a - pdf_b)
        + shift * shift * p_un
    )
    if p_low > 0.0:
        spread += p_low * (lower - expected) ** 2
    if p_high > 0.0:
        spread += p_high * (upper - expected) ** 2
    return expected, max(spread, 0.0), p_un, p_low, p_high


@njit(cache=True, nogil=True)
def _shortfall_moments(
    mean: float, sigma: float, noise_std: float, lower: float, floor: float
) -> tuple[float, float, float]:
    """``E[1(t > 0)]``, ``E[t]`` and ``E[t**2]`` over ``u > lower`` for the
    shortfall ``t = max(floor - u - v, 0)`` of the noisy reading below the floor.

    16-point Gauss-Legendre on four panels over the part of ``u > lower``
    where both the density of ``u`` and the shortfall are above rounding.
    """
    start = max(lower, mean - EXACT_SIGMAS * sigma)
    stop = min(floor + EXACT_SIGMAS * noise_std, mean + EXACT_SIGMAS * sigma)
    p0 = 0.0
    m1 = 0.0
    m2 = 0.0
    if not stop > start:
        return p0, m1, m2
    half = 0.125 * (stop - start)
    for panel in range(4):
        centre = start + (2 * panel + 1) * half
        for k in range(8):
            for sign in (-1.0, 1.0):
                u = centre + sign * half * _GAUSS_NODES[k]
                z = (u - mean) / sigma
                weight = (
                    half * _GAUSS_WEIGHTS[k] * _INV_SQRT_2PI * math.exp(-0.5 * z * z) / sigma
                )
                t = (u - floor) / noise_std
                tail = 0.5 * math.erfc(t * _INV_SQRT_2)
                pdf_t = _INV_SQRT_2PI * math.exp(-0.5 * t * t)
                p0 += weight * tail
                m1 += weight * noise_std * (pdf_t - t * tail)
                m2 += weight * noise_std * noise_std * ((1.0 + t * t) * tail - t * pdf_t)
    return p0, m1, m2


@njit(cache=True, nogil=True)
def censored_measurement_terms(
    mean: float,
    variance: float,
    noise_variance: float,
    lower: float,
    floor: float,
    ceiling: float,
) -> tuple[float, float, float]:
    """Kalman update terms for ``y = clip(max(u, lower) + v, floor, ceiling)``.

    ``u ~ N(mean, variance)`` is the unclipped prediction (``variance`` from the
    state only) and ``v ~ N(0, noise_variance)`` the sensor noise. ``lower`` is
    a cut-off applied before the noise (``-inf`` for none); ``floor`` and
    ``ceiling`` clip the noisy output (``-inf``/``inf`` for none). Returns
    ``(expected, slope, noise)``:

    * ``expected`` is the predicted reading ``E[y]``;
    * ``slope`` is ``Cov(u, y) / Var(u)``, the probability that the reading
      follows ``u``, between 0 and 1. Scale the measurement Jacobian (or the
      sigma-point deviations of ``u``) by it;
    * ``noise`` replaces the sensor noise variance, so the innovation variance
      ``slope**2 * variance + noise`` equals ``Var[y]``. It is never below
      ``NOISE_FLOOR * noise_variance``.

    With every limit more than ``EXACT_SIGMAS`` standard deviations away the
    result is exactly ``(mean, 1.0, noise_variance)``, the unclipped update.
    With no cut-off in reach these are the moments of the two-limit Tobit
    model. With the cut-off in reach the ceiling is taken to be at least five
    noise standard deviations above ``max(lower, floor)``; closer than that the
    moments are approximate (``expected`` stays inside the clip interval).
    """
    state_variance = max(variance, 0.0)
    noise_variance = max(noise_variance, 0.0)
    total_variance = state_variance + noise_variance
    sigma = math.sqrt(state_variance)
    noise_std = math.sqrt(noise_variance)
    if mean - EXACT_SIGMAS * sigma > lower or lower + EXACT_SIGMAS * noise_std < floor:
        reach = EXACT_SIGMAS * math.sqrt(total_variance)
        if mean - reach > floor and mean + reach < ceiling:
            return mean, 1.0, noise_variance
        # The cut-off cannot be seen: noise inside a plain clip.
        expected, spread, p_un, _, _ = censored_gaussian_moments(
            mean, total_variance, floor, ceiling
        )
        return (
            expected,
            p_un,
            max(spread - p_un * p_un * state_variance, NOISE_FLOOR * noise_variance),
        )

    # Below the cut-off the sensor reads the cut-off value plus noise, clipped.
    held, held_noise, _, _, _ = censored_gaussian_moments(
        lower, noise_variance, floor, ceiling
    )
    if not sigma > 0.0:
        return held, 0.0, max(held_noise, NOISE_FLOOR * noise_variance)
    a = (lower - mean) / sigma
    p_low = 0.5 * math.erfc(-a * _INV_SQRT_2)
    p_above = 0.5 * math.erfc(a * _INV_SQRT_2)
    pdf_a = _INV_SQRT_2PI * math.exp(-0.5 * a * a)
    # First and second moments of y about c, the nearer of the two plateaus.
    c = held if mean < lower else mean
    first = p_low * (held - c) + (mean - c) * p_above + sigma * pdf_a
    second = (
        p_low * (held_noise + (held - c) ** 2)
        + ((mean - c) ** 2 + total_variance) * p_above
        + sigma * (mean + lower - 2.0 * c) * pdf_a
    )
    slope = p_above
    if noise_std > 0.0:
        # Above the cut-off the noisy reading can still fall below the floor.
        p0, m1, m2 = _shortfall_moments(mean, sigma, noise_std, lower, floor)
        first += m1
        second += 2.0 * (floor - c) * m1 - m2
        slope -= p0
    if math.isfinite(ceiling):
        # ... or rise above the ceiling.
        total = math.sqrt(total_variance)
        b = (ceiling - mean) / total
        tail = 0.5 * math.erfc(b * _INV_SQRT_2)
        pdf_b = _INV_SQRT_2PI * math.exp(-0.5 * b * b)
        excess = total * (pdf_b - b * tail)
        first -= excess
        second -= 2.0 * (ceiling - c) * excess + total_variance * (
            (1.0 + b * b) * tail - b * pdf_b
        )
        slope -= tail
    slope = min(max(slope, 0.0), 1.0)
    spread = second - first * first
    return (
        min(max(c + first, floor), ceiling),
        slope,
        max(spread - slope * slope * state_variance, NOISE_FLOOR * noise_variance),
    )


@njit(cache=True, nogil=True)
def censored_measurement_update(
    reading: float,
    mean: float,
    variance: float,
    noise_variance: float,
    lower: float,
    floor: float,
    ceiling: float,
    least: float,
    greatest: float,
) -> tuple[float, float, float]:
    """``censored_measurement_terms`` for one ``reading``, with the step bounded.

    The terms give the best *linear* update over all readings under a Gaussian
    prediction of ``u``. On its own that update can move the prediction of
    ``u`` further than one reading can justify, so two bounds apply:

    * ``u`` lies in ``[least, greatest]`` (``-inf``/``inf`` for none). The
      terms are computed with ``variance`` capped at that of an even spread
      over this range, ``(greatest - least)**2 / 12``, so a prediction that is
      much wider than the range does not make a clipped reading look
      uninformative;
    * a reading below the ceiling and more than ``UNCLIPPED_SIGMAS`` noise
      standard deviations above the cut-off and the floor is ``u + v``. The
      step of the prediction of ``u``,
      ``slope * variance / (slope**2 * variance + noise) * (reading - expected)``,
      is then no longer than the unclipped Kalman step
      ``variance / (variance + noise_variance) * (reading - mean)``: the
      returned noise variance is raised until it is. If the step would point
      away from the reading, ``expected`` is set to the reading and the
      prediction does not move. An upward step is bounded in the same way for
      any reading below the ceiling.

    Returns ``(expected, slope, noise)`` as ``censored_measurement_terms``. Far
    from every limit that is exactly ``(mean, 1.0, noise_variance)``; while no
    bound is active it is ``censored_measurement_terms`` unchanged.
    """
    state_variance = max(variance, 0.0)
    noise_variance = max(noise_variance, 0.0)
    span = greatest - least
    expected, slope, noise = censored_measurement_terms(
        mean,
        min(state_variance, span * span / 12.0),
        noise_variance,
        lower,
        floor,
        ceiling,
    )
    if slope == 1.0 and expected == mean:
        return expected, slope, noise
    gained = slope * state_variance
    if not gained > 0.0 or not reading < ceiling:
        return expected, slope, noise
    innovation = slope * gained + noise
    step = gained / innovation * (reading - expected)
    kalman = state_variance / (state_variance + noise_variance) * (reading - mean)
    unclipped = reading > max(lower, floor) + UNCLIPPED_SIGMAS * math.sqrt(noise_variance)
    if not (unclipped or (step > 0.0 and kalman > 0.0)):
        return expected, slope, noise
    if not step * kalman > 0.0:
        return reading, slope, noise
    if abs(step) <= abs(kalman):
        return expected, slope, noise
    # Innovation variance at which the step equals the Kalman step.
    return expected, slope, gained * (reading - expected) / kalman - slope * gained


@njit(cache=True, nogil=True)
def _hazard_excess(a: float) -> tuple[float, float]:
    """``(h - a, 1 - h * (h - a))`` for the standard normal hazard ``h = pdf(a) / P(u > a)``.

    These are the mean (above ``a``) and the variance of a standard normal
    variable known to exceed ``a``.
    """
    if a > _HAZARD_SERIES_SIGMAS:
        # h = a + 1 / (a + 2 / (a + 3 / (a + ...))), evaluated from the tail.
        tail = 0.0
        for k in range(_HAZARD_SERIES_TERMS, 1, -1):
            tail = k / (a + tail)
        excess = 1.0 / (a + tail)
        return excess, excess * (tail - excess)
    upper = 0.5 * math.erfc(a * _INV_SQRT_2)
    hazard = _INV_SQRT_2PI * math.exp(-0.5 * a * a) / upper
    excess = hazard - a
    return excess, 1.0 - hazard * excess


@njit(cache=True, nogil=True)
def truncated_gaussian_moments(
    mean: float, variance: float, lower: float
) -> tuple[float, float]:
    """Mean and variance of ``u`` given ``u >= lower``, for ``u ~ N(mean, variance)``.

    For a limit from above, negate ``mean`` and the limit, then the returned mean.
    """
    if not variance > 0.0:
        return max(mean, lower), 0.0
    s = math.sqrt(variance)
    a = (lower - mean) / s
    if a < -EXACT_SIGMAS:
        return mean, variance
    excess, spread = _hazard_excess(a)
    return lower + s * excess, variance * max(spread, 0.0)


@njit(cache=True, nogil=True)
def non_detection_moments(mean: float, variance: float, lower: float) -> tuple[float, float]:
    """Mean and variance of ``u`` after a reading that did not arrive.

    The sensor reports only while ``u < lower``; its silence says ``u >= lower``
    and nothing else. ``u ~ N(mean, variance)`` is the prediction. The result
    is ``truncated_gaussian_moments``, the fully censored case of the Tobit
    model (Allik et al., 2016), with one bound: a limit more than
    ``SURPRISE_SIGMAS`` standard deviations above the mean says that the
    prediction was wrong, not that ``u`` sits exactly at the limit, so the
    standard deviation is first widened to ``(lower - mean) / SURPRISE_SIGMAS``.
    The returned variance can then exceed ``variance``.

    Returns ``(mean, variance)`` unchanged when there is nothing to use: the
    limit is more than ``EXACT_SIGMAS`` standard deviations below the mean
    (silence was certain) or the variance is not positive.
    """
    if not variance > 0.0:
        return mean, variance
    if lower - mean > SURPRISE_SIGMAS * math.sqrt(variance):
        variance = ((lower - mean) / SURPRISE_SIGMAS) ** 2
    return truncated_gaussian_moments(mean, variance, lower)
