r"""Numba spherical harmonic helpers shared by geomagnetic field models.

The coefficients passed to these kernels are already Schmidt semi-normalized.
The spherical kernels use nanotesla. The polar kernel returns ECEF vectors in SI units.
"""

from __future__ import annotations

import numpy as np
from numba import njit

RE = 6371.2  # Magnetic harmonic reference radius [km].


@njit(cache=True, nogil=True)
def schmidt_table(nmax: int) -> np.ndarray:
    r"""
    Schmidt semi-normalisation factors :math:`S_{n,m}`.

    Folded into the Gauss coefficients rather than applied to the Legendre
    functions, which is algebraically identical and keeps it out of the kernel.

    :param nmax:
        Maximum spherical-harmonic degree.
    :type nmax: int
    :return:
        Array of shape ``(nmax + 1, nmax + 1)``.
    :rtype: numpy.ndarray
    """
    S = np.zeros((nmax + 1, nmax + 1))
    S[0, 0] = 1.0
    for n in range(1, nmax + 1):
        S[n, 0] = S[n - 1, 0] * (2.0 * n - 1.0) / n
        for m in range(1, n + 1):
            S[n, m] = S[n, m - 1] * np.sqrt(
                (n - m + 1.0) * (2.0 if m == 1 else 1.0) / (n + m)
            )
    return S


@njit(cache=True, fastmath=True, nogil=True, inline="always")
def eval_one(
    ri: float,
    th_deg: float,
    ph_deg: float,
    g: np.ndarray,
    h: np.ndarray,
    nmax: int,
    pc: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    dc: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    cosmp: np.ndarray,
    sinmp: np.ndarray,
) -> tuple[float, float, float]:
    r"""
    Evaluate one sample against a single set of Gauss coefficients.

    Shared by both kernels so the recursion exists in exactly one place. The
    scratch arrays are passed in rather than allocated: allocating them per
    sample was most of the cost of the first version of this code.

    :param ri: Geocentric radius [km].
    :type ri: float
    :param th_deg: Geocentric colatitude [deg].
    :type th_deg: float
    :param ph_deg: East longitude [deg].
    :type ph_deg: float
    :param g: Schmidt normalized cosine Gauss coefficients [nT].
    :type g: numpy.ndarray
    :param h: Schmidt normalized sine Gauss coefficients [nT].
    :type h: numpy.ndarray
    :param nmax: Maximum harmonic degree.
    :type nmax: int
    :param pc: Scratch for current Legendre degree.
    :type pc: numpy.ndarray
    :param p1: Scratch for previous Legendre degree.
    :type p1: numpy.ndarray
    :param p2: Scratch for second previous Legendre degree.
    :type p2: numpy.ndarray
    :param dc: Scratch for current colatitude derivative.
    :type dc: numpy.ndarray
    :param d1: Scratch for previous derivative.
    :type d1: numpy.ndarray
    :param d2: Scratch for second previous derivative.
    :type d2: numpy.ndarray
    :param cosmp: Scratch for longitude cosine multiples.
    :type cosmp: numpy.ndarray
    :param sinmp: Scratch for longitude sine multiples.
    :type sinmp: numpy.ndarray
    :return: Radial, southward, and eastward components [nT].
    :rtype: tuple[float, float, float]
    """
    if ri <= 0.0:
        # r=0 is non-physical (the expansion is singular at the origin), but
        # some callers construct a throwaway state at the origin purely for
        # its frame-conversion helpers and never read .B (e.g. the GPS
        # estimator's dummy temp_os). ppigrf's numpy division degrades this
        # to nan with a warning rather than raising; match that instead of
        # a hard ZeroDivisionError from RE / ri below, since Python/numba
        # float division (unlike numpy's) raises on an exact-zero divisor.
        nan = np.nan
        return nan, nan, nan

    # Bphi is expressed as a quotient by sin(theta). At the exact poles both
    # its numerator and denominator vanish, although the physical limiting
    # value is finite. Evaluate the pole limit at a tiny angular offset to
    # avoid 0/0 while retaining the radial and southward components to
    # machine precision.
    if th_deg == 0.0:
        th_deg = 1e-7
    elif th_deg == 180.0:
        th_deg = 180.0 - 1e-7
    th = th_deg * (np.pi / 180.0)
    ph = ph_deg * (np.pi / 180.0)
    sinth = np.sin(th)
    costh = np.cos(th)

    # cos(m*phi), sin(m*phi) by angle addition -- 2 trig calls, not 2*nmax.
    cp = np.cos(ph)
    sp = np.sin(ph)
    cosmp[0] = 1.0
    sinmp[0] = 0.0
    for m in range(1, nmax + 1):
        cosmp[m] = cosmp[m - 1] * cp - sinmp[m - 1] * sp
        sinmp[m] = sinmp[m - 1] * cp + cosmp[m - 1] * sp

    for q in range(nmax + 2):
        p1[q] = 0.0
        d1[q] = 0.0
        p2[q] = 0.0
        d2[q] = 0.0
    p1[0] = 1.0  # P[0,0]; acts as degree n-1 on the first pass

    a_r = RE / ri
    arn = a_r * a_r  # (RE/r)^(n+2) at n = 0

    sr = 0.0
    st = 0.0
    sq = 0.0
    for n in range(1, nmax + 1):
        arn *= a_r
        for m in range(n + 1):
            if n == m:
                pc[n] = sinth * p1[m - 1]
                dc[n] = sinth * d1[m - 1] + costh * p1[n - 1]
            elif n == 1:
                pc[m] = costh * p1[m]
                dc[m] = costh * d1[m] - sinth * p1[m]
            else:
                K = ((n - 1.0) * (n - 1.0) - m * m) / (
                    (2.0 * n - 1.0) * (2.0 * n - 3.0)
                )
                pc[m] = costh * p1[m] - K * p2[m]
                dc[m] = costh * d1[m] - sinth * p1[m] - K * d2[m]
        # One slot past the diagonal is held at zero so that reading degree
        # n-2 at order m = n-1 stays in range.
        pc[n + 1] = 0.0
        dc[n + 1] = 0.0

        for m in range(n + 1):
            gnm = g[n, m]
            hnm = h[n, m]
            cc = gnm * cosmp[m] + hnm * sinmp[m]
            sr += arn * (n + 1.0) * cc * pc[m]
            st -= arn * cc * dc[m]
            sq -= arn * m * (hnm * cosmp[m] - gnm * sinmp[m]) * pc[m]

        p2, p1, pc = p1, pc, p2
        d2, d1, dc = d1, dc, d2

    return sr, st, sq / sinth


@njit(cache=True, nogil=True)
def eval_one_with_rate(
    ri: float,
    theta: float,
    phi: float,
    g: np.ndarray,
    h: np.ndarray,
    g_dot: np.ndarray,
    h_dot: np.ndarray,
    nmax: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""
    Field, its spherical partial derivatives and its coefficient rate.

    The same Legendre recursion as :func:`eval_one`, extended by the second
    colatitude derivative. With :math:`Q = B_\phi \sin\theta` and
    :math:`A_n = (R_E/r)^{n+2}`, every partial below is a term-by-term
    derivative of the three sums of :func:`eval_one`.

    :param ri: Geocentric radius [km].
    :param theta: Geocentric colatitude [rad].
    :param phi: East longitude [rad].
    :param g: Schmidt normalized cosine Gauss coefficients [nT].
    :param h: Schmidt normalized sine Gauss coefficients [nT].
    :param g_dot: Time derivative of ``g`` [nT/s].
    :param h_dot: Time derivative of ``h`` [nT/s].
    :param nmax: Maximum harmonic degree.
    :return: ``field`` (radial, southward, eastward) [nT]; ``partials``
        whose rows are those components and whose columns are the
        derivatives by radius [nT/km], colatitude and longitude [nT/rad];
        ``coefficient_rate``, the field of ``g_dot``, ``h_dot`` [nT/s].
    """
    # The pole handling matches eval_one: the Legendre functions use a tiny
    # angular offset at exactly 0 or 180 degrees.
    if theta == 0.0:
        theta = 1e-7 * (np.pi / 180.0)
    elif theta == np.pi:
        theta = np.pi - 1e-7 * (np.pi / 180.0)
    sinth = np.sin(theta)
    costh = np.cos(theta)
    cp = np.cos(phi)
    sp = np.sin(phi)
    cosmp = np.zeros(nmax + 1)
    sinmp = np.zeros(nmax + 1)
    cosmp[0] = 1.0
    for m in range(1, nmax + 1):
        cosmp[m] = cosmp[m - 1] * cp - sinmp[m - 1] * sp
        sinmp[m] = sinmp[m - 1] * cp + cosmp[m - 1] * sp

    p1 = np.zeros(nmax + 2)
    p2 = np.zeros(nmax + 2)
    pc = np.zeros(nmax + 2)
    d1 = np.zeros(nmax + 2)
    d2 = np.zeros(nmax + 2)
    dc = np.zeros(nmax + 2)
    e1 = np.zeros(nmax + 2)
    e2 = np.zeros(nmax + 2)
    ec = np.zeros(nmax + 2)
    p1[0] = 1.0

    a_r = RE / ri
    arn = a_r * a_r
    br = bt = q = 0.0
    br_r = br_t = br_p = 0.0
    bt_r = bt_t = bt_p = 0.0
    q_r = q_t = q_p = 0.0
    br_c = bt_c = q_c = 0.0
    for n in range(1, nmax + 1):
        arn *= a_r
        for m in range(n + 1):
            if n == m:
                pc[n] = sinth * p1[m - 1]
                dc[n] = sinth * d1[m - 1] + costh * p1[m - 1]
                ec[n] = sinth * e1[m - 1] + 2.0 * costh * d1[m - 1] - sinth * p1[m - 1]
            elif n == 1:
                pc[m] = costh * p1[m]
                dc[m] = costh * d1[m] - sinth * p1[m]
                ec[m] = costh * e1[m] - 2.0 * sinth * d1[m] - costh * p1[m]
            else:
                K = ((n - 1.0) * (n - 1.0) - m * m) / ((2.0 * n - 1.0) * (2.0 * n - 3.0))
                pc[m] = costh * p1[m] - K * p2[m]
                dc[m] = costh * d1[m] - sinth * p1[m] - K * d2[m]
                ec[m] = costh * e1[m] - 2.0 * sinth * d1[m] - costh * p1[m] - K * e2[m]
        pc[n + 1] = 0.0
        dc[n + 1] = 0.0
        ec[n + 1] = 0.0

        radial = -(n + 2.0) / ri
        for m in range(n + 1):
            cc = g[n, m] * cosmp[m] + h[n, m] * sinmp[m]
            ss = h[n, m] * cosmp[m] - g[n, m] * sinmp[m]
            cc_c = g_dot[n, m] * cosmp[m] + h_dot[n, m] * sinmp[m]
            ss_c = h_dot[n, m] * cosmp[m] - g_dot[n, m] * sinmp[m]
            term_r = arn * (n + 1.0) * cc * pc[m]
            term_t = -arn * cc * dc[m]
            term_q = -arn * m * ss * pc[m]
            br += term_r
            bt += term_t
            q += term_q
            br_r += radial * term_r
            bt_r += radial * term_t
            q_r += radial * term_q
            br_t += arn * (n + 1.0) * cc * dc[m]
            bt_t -= arn * cc * ec[m]
            q_t -= arn * m * ss * dc[m]
            br_p += arn * (n + 1.0) * m * ss * pc[m]
            bt_p -= arn * m * ss * dc[m]
            q_p += arn * m * m * cc * pc[m]
            br_c += arn * (n + 1.0) * cc_c * pc[m]
            bt_c -= arn * cc_c * dc[m]
            q_c -= arn * m * ss_c * pc[m]

        p2, p1, pc = p1, pc, p2
        d2, d1, dc = d1, dc, d2
        e2, e1, ec = e1, ec, e2

    field = np.array((br, bt, q / sinth))
    partials = np.empty((3, 3))
    partials[0, 0] = br_r
    partials[0, 1] = br_t
    partials[0, 2] = br_p
    partials[1, 0] = bt_r
    partials[1, 1] = bt_t
    partials[1, 2] = bt_p
    partials[2, 0] = q_r / sinth
    partials[2, 1] = q_t / sinth - q * costh / (sinth * sinth)
    partials[2, 2] = q_p / sinth
    coefficient_rate = np.array((br_c, bt_c, q_c / sinth))
    return field, partials, coefficient_rate


# For sin(theta) below 1e-4, acos(z/r) and the spherical derivatives both
# lose precision. The Cartesian expansion is regular all the way to the axis.
POLAR_SIN_SQUARED = 1e-8


@njit(cache=True, nogil=True)
def polar_field_and_rate(
    fixed: np.ndarray,
    velocity: np.ndarray,
    radius: float,
    g: np.ndarray,
    h: np.ndarray,
    nmax: int,
    rates: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Earth-fixed magnetic field and rate [T, T/s] without longitude.

    For unit position u = (x, y, z) and w = x + i y, each angular term is
    F_nm(z) Re[(g_nm - i h_nm) w**m]. Removing sin(theta)**m from P_nm
    leaves F_nn = 1 and the same off-diagonal Legendre recurrence.
    The rows store F and its first two z derivatives. For the degree sum H
    the field is proportional to ((n+1) H + u dot grad H) u - grad H.
    """
    u = fixed / radius
    dilation = np.dot(u, velocity) / radius
    du = velocity / radius - dilation * u
    z, dz = u[2], du[2]
    w, dw = complex(u[0], u[1]), complex(du[0], du[1])
    previous = np.zeros((nmax + 1, 3))
    current = np.zeros_like(previous)
    current[0, 0] = 1.0
    field, rate = np.zeros(3), np.zeros(3)
    ar = RE / (radius / 1000.0)
    weight = ar * ar * 1e-9
    for n in range(1, nmax + 1):
        weight *= ar
        angular = d_angular = grad_z = d_grad_z = 0.0
        # The complex gradient stores dH/dx - i dH/dy.
        grad_xy = d_grad_xy = 0j
        power, first, second = 1.0 + 0j, 0j, 0j
        for m in range(n + 1):
            if n == m:
                f, fp, fpp = 1.0, 0.0, 0.0
            else:
                k = ((n - 1.0) ** 2 - m * m) / ((2 * n - 1) * (2 * n - 3))
                f = z * current[m, 0] - k * previous[m, 0]
                fp = z * current[m, 1] + current[m, 0] - k * previous[m, 1]
                fpp = z * current[m, 2] + 2 * current[m, 1] - k * previous[m, 2]
            previous[m, 0], previous[m, 1], previous[m, 2] = f, fp, fpp

            c = complex(g[n, m], -h[n, m])
            dc = 0j if rates is None else complex(rates[0][n, m], -rates[1][n, m])
            value = (c * power).real
            change = (dc * power + c * first * dw).real
            angular += f * value
            d_angular += fp * dz * value + f * change
            grad_z += fp * value
            d_grad_z += fpp * dz * value + fp * change
            grad_xy += f * c * first
            d_grad_xy += (fp * dz * c + f * dc) * first + f * c * second * dw
            # w**(m+1) and its first two derivatives with respect to w.
            second = w * second + 2 * first
            first = w * first + power
            power *= w
        previous, current = current, previous
        grad = np.array((grad_xy.real, -grad_xy.imag, grad_z))
        d_grad = np.array((d_grad_xy.real, -d_grad_xy.imag, d_grad_z))
        radial = (n + 1) * angular + np.dot(u, grad)
        d_radial = (n + 1) * d_angular + np.dot(du, grad) + np.dot(u, d_grad)
        term = radial * u - grad
        field += weight * term
        rate += weight * (d_radial * u + radial * du - d_grad - (n + 2) * dilation * term)
    return field, rate
