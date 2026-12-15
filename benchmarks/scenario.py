"""Shared benchmark scenario: one definition used by every runner.

All tools propagate the same rigid spacecraft on the same orbit with the same
physics and the same fixed time step:

* 12 kg spacecraft, principal inertia diag(0.13, 0.10, 0.05) kg m^2, no torques
  (torque-free rigid-body rotation), no wheels.
* 500 km circular orbit (r = 6,878,137 m) inclined 51.6 deg, central gravity
  plus J2 about the inertial z axis.
* EGM2008 gravity (TT-compatible GM, tide-free J2 and its scaling radius).
  The initial altitude is measured from the WGS 84 semi-major axis.
* Fixed-step classic RK4 with dt = 0.25 s, the state recorded at every step.

This module only needs the Python standard library, so the orchestrator can
import it from any interpreter, and so can ``reference_solutions``.
"""

from __future__ import annotations

import math

# Independent reference pins. IERS Conventions (2010) sec. 6.1 and the
# tide-free EGM2008 C20. All runners use R_EARTH for the J2 term.
MU = 3.986004415e14  # m^3/s^2
R_EARTH = 6_378_136.3  # m, gravity scaling radius
J2 = -math.sqrt(5.0) * (-0.484165143790815e-3)
R_GEOMETRY = 6_378_137.0  # m, WGS 84 semi-major axis

MASS = 12.0  # kg
INERTIA_DIAG = (0.13, 0.10, 0.05)  # kg m^2

DT = 0.25  # s

ALTITUDE = 500_000.0  # m
INCLINATION_DEG = 51.6

R0 = (R_GEOMETRY + ALTITUDE, 0.0, 0.0)  # m, inertial
_V_CIRC = math.sqrt(MU / R0[0])
V0 = (0.0, _V_CIRC * math.cos(math.radians(INCLINATION_DEG)),
      _V_CIRC * math.sin(math.radians(INCLINATION_DEG)))  # m/s, inertial

# Attitude: q_b_from_i, scalar first (identity), body rates in rad/s.
Q0 = (1.0, 0.0, 0.0, 0.0)
W0 = (0.01, -0.015, 0.02)

JULIAN_DATE0 = 2_461_000.5  # epoch used by GenADCS 3.0 (time-independent physics)

ORBIT_PERIOD = 2.0 * math.pi * math.sqrt(R0[0] ** 3 / MU)  # s, two-body period

# Durations as fractions of one orbit, for the scaling chart. The last one is
# the headline run used for speed and accuracy.
DURATION_FRACTIONS = (0.125, 0.25, 0.5, 1.0)


def steps_for(fraction: float) -> int:
    """Number of dt steps covering ``fraction`` of an orbit."""
    return int(round(fraction * ORBIT_PERIOD / DT))


SCENARIOS = {
    "coupled": "Attitude + orbit: torque-free rigid body and J2 orbit, integrated together",
    "orbit": "Orbit only: J2 orbit propagation",
}


def quat_b_from_i_to_dcm(q):
    """Inertial-to-body DCM from a scalar-first q_b_from_i (Hamilton formula).

    GenADCS 3.0 propagates q_b_from_i with qdot = -1/2 [0, w] (x) q, which is
    the conjugate of the body-to-inertial Hamilton quaternion, so the standard
    Hamilton rotation matrix of q is the inertial-to-body DCM.
    """
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]


def dcm_angle_deg(a, b) -> float:
    """Rotation angle between two DCMs, in degrees.

    Uses ||A - B||_F = 2*sqrt(2)*sin(theta/2), which stays accurate for the
    tiny angles of an accuracy comparison (acos of the trace does not).
    """
    frob = math.sqrt(sum((a[i][k] - b[i][k]) ** 2 for i in range(3) for k in range(3)))
    return math.degrees(2.0 * math.asin(min(1.0, frob / (2.0 * math.sqrt(2.0)))))


REFERENCE_DIGITS = 40
REFERENCE_SUBDIVISIONS = (1, 2, 4)


def _reference_rhs(y, c):
    """Right-hand side of the scenario in ``decimal.Decimal`` arithmetic."""
    q0, q1, q2, q3, w0, w1, w2, x, y_, z, vx, vy, vz = y
    half, mu, k_j2, i0, i1, i2 = c
    r2 = x * x + y_ * y_ + z * z
    rn = r2.sqrt()
    r3 = r2 * rn
    k = k_j2 / (r2 * r3)
    zz = 5 * z * z / r2
    g = -mu / r3
    return (
        half * (q1 * w0 + q2 * w1 + q3 * w2),
        -half * (q0 * w0 + w1 * q3 - w2 * q2),
        -half * (q0 * w1 + w2 * q1 - w0 * q3),
        -half * (q0 * w2 + w0 * q2 - w1 * q1),
        (i1 - i2) * w1 * w2 / i0,
        (i2 - i0) * w2 * w0 / i1,
        (i0 - i1) * w0 * w1 / i2,
        vx, vy, vz,
        x * (g + k * (zz - 1)),
        y_ * (g + k * (zz - 1)),
        z * (g + k * (zz - 3)),
    )


def _reference_rk4_step(y, h, c):
    k1 = _reference_rhs(y, c)
    h2 = h / 2
    k2 = _reference_rhs(tuple(a + h2 * b for a, b in zip(y, k1)), c)
    k3 = _reference_rhs(tuple(a + h2 * b for a, b in zip(y, k2)), c)
    k4 = _reference_rhs(tuple(a + h * b for a, b in zip(y, k3)), c)
    h6 = h / 6
    return tuple(a + h6 * (b1 + 2 * (b2 + b3) + b4)
                 for a, b1, b2, b3, b4 in zip(y, k1, k2, k3, k4))


def reference_solutions(times):
    """Extended-precision reference states at each time in ``times`` [s].

    Integrates exactly the scenario's equations (central gravity + J2 about the
    inertial z axis; torque-free Euler equations; GenADCS 3.0 quaternion
    kinematics) from the scenario's float64 initial values and constants, taken
    as exact real numbers. Classic RK4 in 40-digit ``decimal`` arithmetic (no
    float64 rounding) runs on the DT grid with steps DT, DT/2 and DT/4, and
    Richardson extrapolation removes the h^4 and then the h^5 error term. A
    time between two grid points gets one last RK4 step of the remaining
    length, taken at each subdivision, so a tool is compared at the epoch its
    state really has.

    Returns ``{time: state}``. Besides the state each entry holds
    ``estimated_error``, the size of the last extrapolation correction before
    conversion to float64. This measures integration convergence only. The
    field ``rk4_truncation`` gives the distance of the plain DT-step RK4
    solution from the reference: the error every exact fixed-step RK4 at DT
    shares before float64 rounding (about 6e-9 m after one orbit).
    """
    import decimal
    from decimal import Decimal

    with decimal.localcontext() as ctx:
        ctx.prec = REFERENCE_DIGITS
        dt = Decimal(DT)
        i0, i1, i2 = (Decimal(v) for v in INERTIA_DIAG)
        consts = (Decimal("0.5"), Decimal(MU),
                  Decimal("1.5") * Decimal(J2) * Decimal(MU) * Decimal(R_EARTH) ** 2, i0, i1, i2)
        y0 = tuple(Decimal(v) for v in Q0 + W0 + R0 + V0)
        # (grid steps before the time, exact remainder [s]) for each time.
        wanted = {}
        for t in sorted({float(t) for t in times}):
            node = int(Decimal(t) / dt)
            wanted[t] = (node, Decimal(t) - node * dt)
        if not wanted:
            return {}
        last = max(node for node, _ in wanted.values())
        nodes = {node for node, _ in wanted.values()}
        levels = []
        for sub in REFERENCE_SUBDIVISIONS:
            h = dt / sub
            y, at_node = y0, {}
            for step in range(last + 1):
                if step in nodes:
                    at_node[step] = y
                if step < last:
                    for _ in range(sub):
                        y = _reference_rk4_step(y, h, consts)
            level = {}
            for t, (node, rest) in wanted.items():
                y = at_node[node]
                if rest:
                    for _ in range(sub):
                        y = _reference_rk4_step(y, rest / sub, consts)
                level[t] = y
            levels.append(level)

        out = {}
        for t in wanted:
            coarse, mid, fine = (level[t] for level in levels)
            first_a = [(16 * b - a) / 15 for a, b in zip(coarse, mid)]
            first_b = [(16 * b - a) / 15 for a, b in zip(mid, fine)]
            best = [(32 * b - a) / 31 for a, b in zip(first_a, first_b)]
            gap = [abs(a - b) for a, b in zip(best, first_b)]
            norm = lambda v: float(sum(x * x for x in v).sqrt())  # noqa: E731
            qn = sum(x * x for x in best[0:4]).sqrt()
            out[t] = {
                "t": t,
                "q_b_from_i": [float(x / qn) for x in best[0:4]],
                "w": [float(x) for x in best[4:7]],
                "r": [float(x) for x in best[7:10]],
                "v": [float(x) for x in best[10:13]],
                "estimated_error": {
                    "position_m": norm(gap[7:10]),
                    "velocity_m_s": norm(gap[10:13]),
                    # Small-angle rotation between the two quaternions.
                    "attitude_deg": math.degrees(2.0 * norm(gap[0:4])),
                    "rate_rad_s": norm(gap[4:7]),
                },
                "rk4_truncation": {
                    "position_m": norm([a - b for a, b in zip(coarse[7:10], best[7:10])]),
                    "attitude_deg": math.degrees(
                        2.0 * norm([a - b for a, b in zip(coarse[0:4], best[0:4])])),
                },
            }
        return out


def check_gravity(model):
    """Check the field before timing, including any equivalent radius scaling."""
    gm = model.gravitational_parameter
    strength = model.zonal_coefficients[0] * model.reference_radius**2
    if (not math.isclose(gm, MU, rel_tol=1e-14)
            or not math.isclose(strength, J2 * R_EARTH**2, rel_tol=1e-14)
            or any(model.zonal_coefficients[1:])):
        raise ValueError("GenADCS gravity differs from the benchmark reference")
