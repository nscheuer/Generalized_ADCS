"""Independent reference for the Sentman free-molecular flat-plate force.

This module does not import GenADCS and does not use the erf closed form. It
integrates the incident momentum and number fluxes of a drifting Maxwellian
gas over the half-space of molecules moving toward the panel (c . n < 0) with
``scipy.integrate.quad``, then adds the momentum of diffusely re-emitted
molecules.

Frame: n is the outward unit normal, vhat the spacecraft velocity relative to
the air, gamma = n . vhat, ell = sqrt(1 - gamma^2) and e2 = (vhat - gamma n)
/ ell. The gas velocity relative to the panel is c = c_mp (-S vhat + xi),
where c_mp = sqrt(2 k T / m) is the most probable thermal speed, S = V / c_mp
is the speed ratio and xi has the density pi^(-3/2) exp(-|xi|^2). With
g(x) = exp(-x^2) / sqrt(pi) and a = S gamma, the fluxes per unit area are

    number flux        N  = n_gas c_mp I1,      I1 = int_{-inf}^{a} (a - x) g(x) dx
    normal momentum    -rho c_mp^2 I2 n,        I2 = int_{-inf}^{a} (a - x)^2 g(x) dx
    tangential mom.    -rho c_mp^2 S ell I1 e2

(the tangential thermal component averages to zero). Diffuse re-emission with
a cosine-law flux and mean re-emission speed v_re pushes back along -n with
N m (sqrt(pi)/2) v_re per unit area (Sentman 1961; Moe & Moe 2005). v_re
follows the Koppenwallner energy-accommodation definition
v_re / V = sqrt((1 + alpha (4 k T_w / (m V^2) - 1)) / 2).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate

BOLTZMANN_J_K = 1.380649e-23
ATOMIC_MASS_KG = 1.66053906660e-27


def thermal_speed(gas_temperature: float, molecular_mass_amu: float) -> float:
    """Most probable thermal speed sqrt(2 k T / m) [m/s]."""
    return math.sqrt(2.0 * BOLTZMANN_J_K * gas_temperature / (molecular_mass_amu * ATOMIC_MASS_KG))


def reemission_speed(speed: float, wall_temperature: float, accommodation: float,
                     molecular_mass_amu: float) -> float:
    """Mean re-emission speed v_re [m/s] (Koppenwallner definition)."""
    mass = molecular_mass_amu * ATOMIC_MASS_KG
    ratio_sq = 0.5 * (1.0 + accommodation * (4.0 * BOLTZMANN_J_K * wall_temperature / (mass * speed**2) - 1.0))
    return speed * math.sqrt(ratio_sq)


def _half_range_moments(a: float) -> tuple[float, float]:
    """I1 and I2 of the module docstring by adaptive quadrature."""
    g = lambda x: math.exp(-x * x) / math.sqrt(math.pi)
    # The integrand is negligible 40 below min(a, 0) and above 40 (exp(-1600)),
    # so the range is cut there and split at the Gaussian peak; a wide
    # interval would let the quadrature step over the peak.
    split = min(a, 0.0)
    bounds = ((split - 40.0, split), (split, min(a, 40.0)))

    def moment(power: int) -> float:
        return sum(
            integrate.quad(lambda x: (a - x) ** power * g(x), lo, hi,
                           epsabs=0.0, epsrel=2e-14, limit=400)[0]
            for lo, hi in bounds if hi > lo
        )

    return moment(1), moment(2)


def panel_force(velocity_b, density: float, normal, area: float, gas_temperature: float,
                wall_temperature: float, accommodation: float, molecular_mass_amu: float) -> np.ndarray:
    """Force on one one-sided panel in the body frame [N]."""
    velocity_b = np.asarray(velocity_b, dtype=float)
    normal = np.asarray(normal, dtype=float)
    speed = float(np.linalg.norm(velocity_b))
    if speed == 0.0 or density <= 0.0:
        return np.zeros(3)
    vhat = velocity_b / speed
    c_mp = thermal_speed(gas_temperature, molecular_mass_amu)
    s = speed / c_mp
    gamma = float(normal @ vhat)
    tangential = vhat - gamma * normal
    ell = float(np.linalg.norm(tangential))
    e2 = tangential / ell if ell > 0.0 else np.zeros(3)
    i1, i2 = _half_range_moments(s * gamma)
    v_re = reemission_speed(speed, wall_temperature, accommodation, molecular_mass_amu)
    incident = density * c_mp**2 * (-i2 * normal - s * ell * i1 * e2)
    reemitted = -normal * density * c_mp * i1 * (math.sqrt(math.pi) / 2.0) * v_re
    return area * (incident + reemitted)


def panel_coefficients(velocity_b, normal, gas_temperature: float, wall_temperature: float,
                       accommodation: float, molecular_mass_amu: float) -> tuple[float, float]:
    """Drag and lift coefficients (C_D, C_L) of one panel, from :func:`panel_force`."""
    velocity_b = np.asarray(velocity_b, dtype=float)
    normal = np.asarray(normal, dtype=float)
    speed = float(np.linalg.norm(velocity_b))
    vhat = velocity_b / speed
    force = panel_force(velocity_b, 1.0, normal, 1.0, gas_temperature, wall_temperature,
                        accommodation, molecular_mass_amu)
    pressure = 0.5 * speed**2
    gamma = float(normal @ vhat)
    ell = math.sqrt(max(0.0, 1.0 - gamma * gamma))
    lift_direction = (gamma * vhat - normal) / ell if ell > 0.0 else np.zeros(3)
    return float(-force @ vhat / pressure), float(force @ lift_direction / pressure)


def body_force_torque(velocity_b, density: float, normals, arms, areas, gas_temperature: float,
                      wall_temperature: float, accommodation: float, molecular_mass_amu: float
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Total body-frame force [N] and torque sum(arm x force) [N m]."""
    force = np.zeros(3)
    torque = np.zeros(3)
    for normal, arm, area in zip(np.asarray(normals), np.asarray(arms), np.asarray(areas)):
        f = panel_force(velocity_b, density, normal, area, gas_temperature, wall_temperature,
                        accommodation, molecular_mass_amu)
        force += f
        torque += np.cross(arm, f)
    return force, torque


def rotation_b_from_i(q) -> np.ndarray:
    """Rotation matrix taking inertial vectors to the body frame for q = [w, x, y, z].

    Written out from the scalar-first quaternion; matches GenADCS's
    convention that ``q_b_from_i`` maps inertial to body coordinates.
    """
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
    ])
