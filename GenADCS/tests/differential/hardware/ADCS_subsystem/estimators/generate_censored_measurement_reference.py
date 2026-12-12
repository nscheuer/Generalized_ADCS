"""Generate censored_measurement_reference.py with mpmath (not run by pytest).

    pip install mpmath   # test-time only; GenADCS does not depend on it
    python generate_censored_measurement_reference.py > censored_measurement_reference.py

The kernels in GenADCS/backends/*/.../censored_measurement.* are re-implemented
here, operation for operation, in 60-digit arithmetic. For every output this
gives

* the exact value of the double-precision formula (same constants and
  quadrature nodes as the backends, no rounding), and
* its condition number ``kappa = sum_k |d out / d delta_k| / |out|``, where
  ``delta_k`` is a relative error in the result of the k-th rounded operation
  (every +, -, *, / and every exp, erfc, sqrt). A backend whose operations are
  each accurate to ``r`` relative error is then within ``r * kappa`` of the
  exact value to first order.

The backends differ from each other only in those rounding errors: the C
library ``exp`` and ``erfc`` differ between platforms (glibc, macOS, Windows
UCRT), Rust uses its own ``erfc``, and C++ compilers may fuse a multiply-add.
The differential test therefore compares each backend with the exact value at
a tolerance proportional to ``kappa`` rather than one backend with another.
"""

from __future__ import annotations

import math
from typing import Callable

import mpmath as mp

mp.mp.dps = 60

# ---------------------------------------------------------------------------
# Rounded arithmetic with one perturbation slot per operation
# ---------------------------------------------------------------------------


class Tape:
    """Counts rounded operations; multiplies the result of operation ``k`` by
    ``1 + delta[k]``."""

    def __init__(self, delta: dict[int, mp.mpf] | None = None):
        self.count = 0
        self.delta = delta or {}

    def round(self, value: mp.mpf) -> mp.mpf:
        k = self.count
        self.count += 1
        d = self.delta.get(k)
        return value * (1 + d) if d is not None and mp.isfinite(value) else value


TAPE = Tape()


def _v(x) -> mp.mpf:
    return x.v if isinstance(x, R) else mp.mpf(x)


def _d(x) -> float:
    return x.d if isinstance(x, R) else float(x)


class R:
    """A double-precision value: ``v`` is exact (every arithmetic result is one
    rounded operation of the tape), ``d`` is the same computation in doubles.

    Comparisons, ``max`` and ``min`` use ``d``, so the exact value follows the
    branches that the backends take. A case on a branch boundary (the hazard
    switch at exactly 3 standard deviations, say) is decided by the rounding
    of IEEE operations, which is the same on every platform.
    """

    __slots__ = ("v", "d")

    def __init__(self, v, d=None):
        self.v = _v(v)
        self.d = _d(v) if d is None else d

    def __add__(self, o):
        return R(TAPE.round(self.v + _v(o)), self.d + _d(o))

    def __radd__(self, o):
        return R(TAPE.round(_v(o) + self.v), _d(o) + self.d)

    def __sub__(self, o):
        return R(TAPE.round(self.v - _v(o)), self.d - _d(o))

    def __rsub__(self, o):
        return R(TAPE.round(_v(o) - self.v), _d(o) - self.d)

    def __mul__(self, o):
        return R(TAPE.round(self.v * _v(o)), self.d * _d(o))

    def __rmul__(self, o):
        return R(TAPE.round(_v(o) * self.v), _d(o) * self.d)

    def __truediv__(self, o):
        return R(TAPE.round(self.v / _v(o)), self.d / _d(o))

    def __rtruediv__(self, o):
        return R(TAPE.round(_v(o) / self.v), _d(o) / self.d)

    def __neg__(self):
        return R(-self.v, -self.d)

    def __lt__(self, o):
        return self.d < _d(o)

    def __le__(self, o):
        return self.d <= _d(o)

    def __gt__(self, o):
        return self.d > _d(o)

    def __ge__(self, o):
        return self.d >= _d(o)

    def __eq__(self, o):
        return self.d == _d(o)

    def __hash__(self):
        return hash(self.d)


def _lib(f: Callable, f_double: Callable) -> Callable[[R], R]:
    def call(x):
        x = R(x)
        try:
            double = f_double(x.d)
        except (OverflowError, ValueError):
            double = math.nan
        return R(TAPE.round(f(x.v)), double)

    return call


exp = _lib(mp.exp, math.exp)
erfc = _lib(mp.erfc, math.erfc)
sqrt = _lib(mp.sqrt, math.sqrt)


def rmax(a, b) -> R:
    a, b = R(a), R(b)
    return a if a.d >= b.d else b


def rmin(a, b) -> R:
    a, b = R(a), R(b)
    return a if a.d <= b.d else b


def isfinite(x) -> bool:
    return math.isfinite(_d(x))


# ---------------------------------------------------------------------------
# The kernels (same formulas, constants and nodes as the three backends)
# ---------------------------------------------------------------------------

EXACT_SIGMAS = 8.5
NOISE_FLOOR = 1e-6
UNCLIPPED_SIGMAS = 5.0
INV_SQRT_2 = 0.7071067811865476
INV_SQRT_2PI = 0.3989422804014327
GAUSS_NODES = (
    0.09501250983763744, 0.2816035507792589, 0.45801677765722737, 0.6178762444026438,
    0.755404408355003, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499,
)
GAUSS_WEIGHTS = (
    0.1894506104550685, 0.18260341504492358, 0.16915651939500254, 0.14959598881657674,
    0.12462897125553388, 0.09515851168249279, 0.062253523938647894, 0.027152459411754096,
)


def censored_gaussian_moments(mean, variance, lower, upper):
    mean, variance, lower, upper = R(mean), R(variance), R(lower), R(upper)
    if not variance > 0.0:
        if mean < lower:
            return lower, R(0), R(0), R(1), R(0)
        if mean > upper:
            return upper, R(0), R(0), R(0), R(1)
        return mean, R(0), R(1), R(0), R(0)
    s = sqrt(variance)
    a = (lower - mean) / s
    b = (upper - mean) / s
    p_low = 0.5 * erfc(-a * INV_SQRT_2)
    p_high = 0.5 * erfc(b * INV_SQRT_2)
    if a > 0.0:
        p_un = 0.5 * erfc(a * INV_SQRT_2) - p_high
    else:
        p_un = 0.5 * erfc(-b * INV_SQRT_2) - p_low
    p_un = rmin(rmax(p_un, 0.0), 1.0)
    pdf_a = INV_SQRT_2PI * exp(-0.5 * a * a)
    pdf_b = INV_SQRT_2PI * exp(-0.5 * b * b)
    a_pdf = a * pdf_a if pdf_a > 0.0 else R(0)
    b_pdf = b * pdf_b if pdf_b > 0.0 else R(0)
    expected = mean * p_un + s * (pdf_a - pdf_b)
    if p_low > 0.0:
        expected = expected + lower * p_low
    if p_high > 0.0:
        expected = expected + upper * p_high
    shift = mean - expected
    spread = variance * (p_un + a_pdf - b_pdf) + 2.0 * shift * s * (pdf_a - pdf_b) + shift * shift * p_un
    if p_low > 0.0:
        spread = spread + p_low * ((lower - expected) * (lower - expected))
    if p_high > 0.0:
        spread = spread + p_high * ((upper - expected) * (upper - expected))
    return expected, rmax(spread, 0.0), p_un, p_low, p_high


def _shortfall_moments(mean, sigma, noise_std, lower, floor):
    start = rmax(lower, mean - EXACT_SIGMAS * sigma)
    stop = rmin(floor + EXACT_SIGMAS * noise_std, mean + EXACT_SIGMAS * sigma)
    p0, m1, m2 = R(0), R(0), R(0)
    if not stop > start:
        return p0, m1, m2
    half = 0.125 * (stop - start)
    for panel in range(4):
        centre = start + (2 * panel + 1) * half
        for k in range(8):
            for sign in (-1.0, 1.0):
                u = centre + sign * half * GAUSS_NODES[k]
                z = (u - mean) / sigma
                weight = half * GAUSS_WEIGHTS[k] * INV_SQRT_2PI * exp(-0.5 * z * z) / sigma
                t = (u - floor) / noise_std
                tail = 0.5 * erfc(t * INV_SQRT_2)
                pdf_t = INV_SQRT_2PI * exp(-0.5 * t * t)
                p0 = p0 + weight * tail
                m1 = m1 + weight * noise_std * (pdf_t - t * tail)
                m2 = m2 + weight * noise_std * noise_std * ((1.0 + t * t) * tail - t * pdf_t)
    return p0, m1, m2


def censored_measurement_terms(mean, variance, noise_variance, lower, floor, ceiling):
    mean, lower, floor, ceiling = R(mean), R(lower), R(floor), R(ceiling)
    state_variance = rmax(variance, 0.0)
    noise_variance = rmax(noise_variance, 0.0)
    total_variance = state_variance + noise_variance
    sigma = sqrt(state_variance)
    noise_std = sqrt(noise_variance)
    if mean - EXACT_SIGMAS * sigma > lower or lower + EXACT_SIGMAS * noise_std < floor:
        reach = EXACT_SIGMAS * sqrt(total_variance)
        if mean - reach > floor and mean + reach < ceiling:
            return mean, R(1), noise_variance
        expected, spread, p_un, _, _ = censored_gaussian_moments(mean, total_variance, floor, ceiling)
        return expected, p_un, rmax(spread - p_un * p_un * state_variance, NOISE_FLOOR * noise_variance)
    held, held_noise, _, _, _ = censored_gaussian_moments(lower, noise_variance, floor, ceiling)
    if not sigma > 0.0:
        return held, R(0), rmax(held_noise, NOISE_FLOOR * noise_variance)
    a = (lower - mean) / sigma
    p_low = 0.5 * erfc(-a * INV_SQRT_2)
    p_above = 0.5 * erfc(a * INV_SQRT_2)
    pdf_a = INV_SQRT_2PI * exp(-0.5 * a * a)
    c = held if mean < lower else mean
    first = p_low * (held - c) + (mean - c) * p_above + sigma * pdf_a
    second = (
        p_low * (held_noise + (held - c) * (held - c))
        + ((mean - c) * (mean - c) + total_variance) * p_above
        + sigma * (mean + lower - 2.0 * c) * pdf_a
    )
    slope = p_above
    if noise_std > 0.0:
        p0, m1, m2 = _shortfall_moments(mean, sigma, noise_std, lower, floor)
        first = first + m1
        second = second + (2.0 * (floor - c) * m1 - m2)
        slope = slope - p0
    if isfinite(ceiling):
        total = sqrt(total_variance)
        b = (ceiling - mean) / total
        tail = 0.5 * erfc(b * INV_SQRT_2)
        pdf_b = INV_SQRT_2PI * exp(-0.5 * b * b)
        excess = total * (pdf_b - b * tail)
        first = first - excess
        second = second - (2.0 * (ceiling - c) * excess + total_variance * ((1.0 + b * b) * tail - b * pdf_b))
        slope = slope - tail
    slope = rmin(rmax(slope, 0.0), 1.0)
    spread = second - first * first
    return (
        rmin(rmax(c + first, floor), ceiling),
        slope,
        rmax(spread - slope * slope * state_variance, NOISE_FLOOR * noise_variance),
    )


def censored_measurement_update(reading, mean, variance, noise_variance, lower, floor, ceiling, least, greatest):
    reading, mean, lower, floor, ceiling = R(reading), R(mean), R(lower), R(floor), R(ceiling)
    state_variance = rmax(variance, 0.0)
    noise_variance = rmax(noise_variance, 0.0)
    span = R(greatest) - least
    expected, slope, noise = censored_measurement_terms(
        mean, rmin(state_variance, span * span / 12.0), noise_variance, lower, floor, ceiling
    )
    if slope == 1.0 and expected == mean:
        return expected, slope, noise
    gained = slope * state_variance
    if not gained > 0.0 or not reading < ceiling:
        return expected, slope, noise
    innovation = slope * gained + noise
    step = gained / innovation * (reading - expected)
    kalman = state_variance / (state_variance + noise_variance) * (reading - mean)
    unclipped = reading > rmax(lower, floor) + UNCLIPPED_SIGMAS * sqrt(noise_variance)
    if not (unclipped or (step > 0.0 and kalman > 0.0)):
        return expected, slope, noise
    if not step * kalman > 0.0:
        expected = reading
    elif abs(step.d) > abs(kalman.d):
        noise = gained * (reading - expected) / kalman - slope * gained
    return expected, slope, noise


# ---------------------------------------------------------------------------
# Cases (shared with test_censored_measurement_differential.py)
# ---------------------------------------------------------------------------

inf = math.inf

# (mean, variance, lower, upper)
MOMENT_CASES = [
    (0.0, 1.0, 0.0, inf),
    (0.4, 0.25, 0.0, 0.9),
    (-3.0, 1.0, 0.0, 2.5),
    (0.7, 0.04, 0.1, 0.9),
    (14.0, 1.0, 0.0, 2.5),
    (-12.0, 1.0, 0.0, 2.5),
    (0.3, 0.04, -inf, inf),
    (1.0, 0.0, 0.0, 2.0),
]

# (mean, variance, noise variance, lower, floor, ceiling)
TERM_CASES = [
    (0.5, 1e-4, 6.25e-10, 0.0, 0.0, 2.5),
    (0.0, 2.5e-3, 4e-6, 0.0, 0.0, 2.5),
    (-0.03, 2.5e-3, 4e-6, 2e-3, 0.0, 2.5),
    (0.01, 4e-6, 2.5e-3, -1e-3, 0.0, 2.5),
    (2.49, 1e-4, 1e-6, 0.0, 0.0, 2.5),
    (0.88, 0.04, 1e-4, 0.0, 0.0, 0.9),
    (-2.0, 2.5e-3, 4e-6, 0.0, 0.0, 2.5),
    (0.1, 1e-4, 1e-6, -inf, -0.2, 0.2),
    (1e-5, 1e-10, 6.25e-10, 0.0, 0.0, 2.5),
]

# (reading, mean, variance, noise variance, lower, floor, ceiling, least, greatest)
UPDATE_CASES = [
    (0.52, 0.5, 1e-4, 6.25e-10, 0.0, 0.0, 2.5, -1.0, 1.0),
    (0.005, -0.0025, 2.5e-5, 6.25e-8, 0.0, 0.0, 2.5, -1.0, 1.0),
    (0.3, -0.05, 2.5e-3, 2.5e-5, 0.0, 0.0, 2.5, -1.0, 1.0),
    (0.8, 0.92, 4e-4, 2.5e-5, 0.0, 0.0, 0.9, -1.0, 1.0),
    (0.899, 0.95, 2.5e-3, 1e-6, 0.0, 0.0, 0.9, -1.0, 1.0),
    (0.0, 0.4, 100.0, 0.01, -inf, 0.0, 0.9, -0.6, 1.1),
    (0.02, 0.7, 3.0, 2.5e-5, 2e-3, 0.0, 1.0, -0.998, 1.002),
    (0.4, -0.3, 0.5, 4e-6, 0.0, 0.0, 2.5, -inf, inf),
]


def exact_and_kappa(kernel: Callable, case: tuple) -> tuple[list[float], list[float]]:
    """Exact outputs (rounded to double) and their condition numbers."""
    global TAPE
    TAPE = Tape()
    base = [o.v for o in kernel(*case)]
    count = TAPE.count
    eps = mp.mpf(10) ** -30
    sens = [mp.mpf(0)] * len(base)
    for k in range(count):
        TAPE = Tape({k: eps})
        out = [o.v for o in kernel(*case)]
        assert TAPE.count == count, "a perturbation changed a branch"
        for i, (o, b) in enumerate(zip(out, base)):
            if mp.isfinite(b):
                sens[i] += abs(o - b) / eps
    kappa = [float(s / abs(b)) if b != 0 and mp.isfinite(b) else 0.0 for s, b in zip(sens, base)]
    return [to_double(b) if mp.isfinite(b) else float(b) for b in base], kappa


def to_double(r: mp.mpf) -> float:
    """Nearest double. ``float()`` of an mpf rounds twice in the subnormal range."""
    if r != 0 and abs(r) < mp.mpf(2) ** -1022:
        return math.ldexp(int(mp.nint(r * mp.mpf(2) ** 1074)), -1074)
    return float(r)


def _fmt(x: float) -> str:
    return "inf" if x == inf else "-inf" if x == -inf else repr(x)


def _table(name: str, kernel: Callable, cases: list[tuple]) -> list[str]:
    lines = [f"{name} = ["]
    for case in cases:
        values, kappa = exact_and_kappa(kernel, case)
        lines.append(f"    (  # kappa: {', '.join(f'{k:.3g}' for k in kappa)}")
        lines.append(f"        ({', '.join(_fmt(c) for c in case)}),")
        lines.append(f"        ({', '.join(_fmt(v) for v in values)}),")
        lines.append(f"        ({', '.join(repr(float(f'{k:.3g}')) for k in kappa)}),")
        lines.append("    ),")
    lines.append("]")
    return lines


def main() -> None:
    lines = [
        '"""Exact outputs of the censored-measurement kernels and their condition numbers.',
        "",
        "Generated by generate_censored_measurement_reference.py (mpmath "
        f"{mp.__version__}, {mp.mp.dps} digits); do not edit by hand. Each entry is",
        "(arguments, exact outputs rounded to double, condition number of each output).",
        '"""',
        "",
        "from math import inf",
        "",
    ]
    lines += _table("MOMENTS", censored_gaussian_moments, MOMENT_CASES) + [""]
    lines += _table("TERMS", censored_measurement_terms, TERM_CASES) + [""]
    lines += _table("UPDATES", censored_measurement_update, UPDATE_CASES)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
