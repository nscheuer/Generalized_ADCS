r"""Sentman free-molecular drag force and torque models.

The projected-area model treats the air as a cold beam: every molecule
arrives along the flow, a panel edge-on to the flow feels nothing, and the
drag coefficient is a number the user supplies. In the thermosphere the
molecules also have thermal motion. How much depends on the speed ratio

.. math::

    S = \frac{V}{\sqrt{2 k T_\infty / m}},

the flow speed divided by the most probable thermal speed of the gas. At
7.6 km/s and exospheric temperatures of 600 K to 1500 K, :math:`S` runs from
roughly 10 down to 6. A fraction of the molecules then reach panels that the
cold-beam model calls shadowed, and an edge-on panel still feels a shear
force.

These models use Sentman's (1961) one-sided flat-plate coefficients with
diffuse re-emission, in the form given by Moe & Moe (2005) and Doornbos
(2012, chapter 3). For a panel with unit normal :math:`\mathbf{n}_k`, flow
direction :math:`\hat{\mathbf{v}}` (the spacecraft velocity relative to the
air, body frame), :math:`\gamma_k = \mathbf{n}_k \cdot \hat{\mathbf{v}}` and
:math:`\ell_k = \sqrt{1 - \gamma_k^2}`:

.. math::

    P_k = \frac{e^{-\gamma_k^2 S^2}}{S}, \quad
    G = \frac{1}{2 S^2}, \quad
    Q = 1 + G, \quad
    Z_k = 1 + \operatorname{erf}(\gamma_k S) = \operatorname{erfc}(-\gamma_k S),

.. math::

    C_{D,k} = \frac{P_k}{\sqrt{\pi}} + \gamma_k Q Z_k
              + \frac{\gamma_k}{2}\frac{v_{re}}{V}\left(\sqrt{\pi}\gamma_k Z_k + P_k\right),
    \qquad
    C_{L,k} = \ell_k G Z_k
              + \frac{\ell_k}{2}\frac{v_{re}}{V}\left(\sqrt{\pi}\gamma_k Z_k + P_k\right),

with the re-emission speed ratio from the energy accommodation coefficient
:math:`\alpha` and the wall temperature :math:`T_w` (Koppenwallner form):

.. math::

    \frac{v_{re}}{V} = \sqrt{\tfrac{1}{2}\left[1 + \alpha\left(\frac{4 k T_w}{m V^2} - 1\right)\right]}.

The force on panel :math:`k`, in the body frame, is

.. math::

    \mathbf{f}_k = \tfrac{1}{2}\rho V^2 A_k
    \left(-C_{D,k}\hat{\mathbf{v}} + C_{L,k}\hat{\mathbf{l}}_k\right),
    \qquad
    \hat{\mathbf{l}}_k = \frac{\gamma_k\hat{\mathbf{v}} - \mathbf{n}_k}{\ell_k}.

Where :math:`\ell_k = 0` the lift coefficient is zero too, and any finite
direction will do; the code divides by 1 there. The torque about the center
of mass is :math:`\sum_k \mathbf{r}_k \times \mathbf{f}_k`.

Panels are one-sided, as in the projected-area model: describe a closed body
with outward normals and a thin panel as a front/back pair. There is no
clipping. A back face fades out smoothly as :math:`Z_k \to 0`.

In the cold-beam limit (:math:`S \to \infty`, :math:`\alpha = 1`,
:math:`T_w = 0`) the force equals the projected-area model with
:math:`C_d = 2` on every panel.

References
----------
L. H. Sentman, *Free Molecule Flow Theory and Its Application to the
Determination of Aerodynamic Forces*, Lockheed Missiles and Space Co.,
report LMSC-448514, 1961. `doi:10.21236/AD0265409
<https://doi.org/10.21236/AD0265409>`__

K. Moe and M. M. Moe, "Gas-surface interactions and satellite drag
coefficients," *Planetary and Space Science*, Vol. 53, No. 8, 2005,
pp. 793-801. `doi:10.1016/j.pss.2005.03.005
<https://doi.org/10.1016/j.pss.2005.03.005>`__

E. Doornbos, "Satellite Dynamics and Non-Gravitational Force Modelling," in
*Thermospheric Density and Wind Determination from Satellite Dynamics*,
Springer Theses, 2012, pp. 59-89. `doi:10.1007/978-3-642-25129-0_3
<https://doi.org/10.1007/978-3-642-25129-0_3>`__
"""

import math

import numpy as np
from numba import njit

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware.satellite_geometry import SatelliteGeometry
from GenADCS.backends.python.helpers.math.frames.frames import (
    body_to_inertial,
    inertial_to_body,
)

from .._geometry import prepare_panels

BOLTZMANN_J_K = 1.380649e-23
ATOMIC_MASS_KG = 1.66053906660e-27
_SQRT_PI = math.sqrt(math.pi)


@njit(cache=True, nogil=True)
def _check_parameters(
    gas_temperature: float,
    wall_temperature: float,
    accommodation: float,
    molecular_mass_amu: float,
) -> None:
    # Written so that NaN fails every test.
    if not (
        gas_temperature > 0.0
        and wall_temperature >= 0.0
        and 0.0 <= accommodation <= 1.0
        and molecular_mass_amu > 0.0
        and gas_temperature < np.inf
        and wall_temperature < np.inf
        and molecular_mass_amu < np.inf
    ):
        raise ValueError("invalid Sentman gas-surface parameters")


@njit(cache=True, nogil=True)
def sentman_speed_ratio(speed: float, gas_temperature: float, molecular_mass_amu: float) -> float:
    r"""Return the speed ratio :math:`S = V / \sqrt{2 k T_\infty / m}`.

    :param speed: Flow speed [m/s].
    :type speed: float
    :param gas_temperature: Free-stream gas temperature :math:`T_\infty` [K].
    :type gas_temperature: float
    :param molecular_mass_amu: Mean molecular mass of the gas [amu].
    :type molecular_mass_amu: float

    :return: Speed ratio [-].
    :rtype: float
    """
    mass = molecular_mass_amu * ATOMIC_MASS_KG
    return speed / math.sqrt(2.0 * BOLTZMANN_J_K * gas_temperature / mass)


@njit(cache=True, nogil=True)
def _reemission_ratio_unchecked(
    speed: float,
    wall_temperature: float,
    accommodation: float,
    molecular_mass_amu: float,
) -> float:
    mass = molecular_mass_amu * ATOMIC_MASS_KG
    thermal = 4.0 * BOLTZMANN_J_K * wall_temperature / (mass * speed * speed)
    return math.sqrt(0.5 * (1.0 + accommodation * (thermal - 1.0)))


@njit(cache=True, nogil=True)
def sentman_reemission_ratio(
    speed: float,
    wall_temperature: float,
    accommodation: float,
    molecular_mass_amu: float,
) -> float:
    r"""Return the re-emission speed over the flow speed, :math:`v_{re}/V`.

    :param speed: Flow speed [m/s].
    :type speed: float
    :param wall_temperature: Panel temperature :math:`T_w` [K].
    :type wall_temperature: float
    :param accommodation: Energy accommodation coefficient :math:`\alpha` in [0, 1].
    :type accommodation: float
    :param molecular_mass_amu: Mean molecular mass of the gas [amu].
    :type molecular_mass_amu: float

    :return: Re-emission speed ratio [-].
    :rtype: float
    """
    if not (speed > 0.0) or not math.isfinite(speed):
        raise ValueError("speed must be positive and finite")
    return _reemission_ratio_unchecked(speed, wall_temperature, accommodation, molecular_mass_amu)


@njit(cache=True, nogil=True)
def sentman_drag_coefficients(
    velocity_b: np.ndarray,
    normals_b: np.ndarray,
    gas_temperature: float,
    wall_temperature: float,
    accommodation: float,
    molecular_mass_amu: float,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return per-panel Sentman drag and lift coefficients.

    :param velocity_b: Spacecraft velocity relative to the atmosphere in body coordinates [m/s].
    :type velocity_b: np.ndarray
    :param normals_b: Unit outward panel normals in body coordinates, shape (N, 3).
    :type normals_b: np.ndarray
    :param gas_temperature: Free-stream gas temperature [K].
    :type gas_temperature: float
    :param wall_temperature: Panel temperature [K].
    :type wall_temperature: float
    :param accommodation: Energy accommodation coefficient in [0, 1].
    :type accommodation: float
    :param molecular_mass_amu: Mean molecular mass of the gas [amu].
    :type molecular_mass_amu: float

    :return: Drag coefficients :math:`C_D` and lift coefficients :math:`C_L`, each shape (N,), referenced to each panel's own area.
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    _check_parameters(gas_temperature, wall_temperature, accommodation, molecular_mass_amu)
    count = normals_b.shape[0]
    drag = np.zeros(count)
    lift = np.zeros(count)
    speed = math.sqrt(
        velocity_b[0] * velocity_b[0]
        + velocity_b[1] * velocity_b[1]
        + velocity_b[2] * velocity_b[2]
    )
    if speed == 0.0:
        return drag, lift
    s = sentman_speed_ratio(speed, gas_temperature, molecular_mass_amu)
    reemission = _reemission_ratio_unchecked(
        speed, wall_temperature, accommodation, molecular_mass_amu
    )
    g = 1.0 / (2.0 * s * s)
    q = 1.0 + g
    for k in range(count):
        gamma = (
            normals_b[k, 0] * velocity_b[0]
            + normals_b[k, 1] * velocity_b[1]
            + normals_b[k, 2] * velocity_b[2]
        ) / speed
        ell = math.sqrt(max(0.0, 1.0 - gamma * gamma))
        p = math.exp(-(gamma * s) * (gamma * s)) / s
        z = math.erfc(-gamma * s)
        reemit = 0.5 * reemission * (_SQRT_PI * gamma * z + p)
        drag[k] = p / _SQRT_PI + gamma * q * z + gamma * reemit
        lift[k] = ell * g * z + ell * reemit
    return drag, lift


@njit(cache=True, nogil=True)
def sentman_face_forces(
    velocity_b: np.ndarray,
    density: float,
    normals_b: np.ndarray,
    areas: np.ndarray,
    gas_temperature: float,
    wall_temperature: float,
    accommodation: float,
    molecular_mass_amu: float,
) -> np.ndarray:
    r"""Return the Sentman force on every panel in body coordinates [N].

    :param velocity_b: Spacecraft velocity relative to the atmosphere in body coordinates [m/s].
    :type velocity_b: np.ndarray
    :param density: Atmospheric mass density [kg/m^3].
    :type density: float
    :param normals_b: Unit outward panel normals in body coordinates, shape (N, 3).
    :type normals_b: np.ndarray
    :param areas: Panel surface areas [m^2], shape (N,).
    :type areas: np.ndarray
    :param gas_temperature: Free-stream gas temperature [K].
    :type gas_temperature: float
    :param wall_temperature: Panel temperature [K].
    :type wall_temperature: float
    :param accommodation: Energy accommodation coefficient in [0, 1].
    :type accommodation: float
    :param molecular_mass_amu: Mean molecular mass of the gas [amu].
    :type molecular_mass_amu: float

    :return: Panel forces in body coordinates [N], shape (N, 3).
    :rtype: np.ndarray
    """
    if len(normals_b) != len(areas):
        raise ValueError("panel arrays must have matching row counts")
    _check_parameters(gas_temperature, wall_temperature, accommodation, molecular_mass_amu)
    count = len(areas)
    forces = np.zeros((count, 3))
    speed = math.sqrt(
        velocity_b[0] * velocity_b[0]
        + velocity_b[1] * velocity_b[1]
        + velocity_b[2] * velocity_b[2]
    )
    if density <= 0.0 or speed == 0.0:
        return forces
    drag, lift = sentman_drag_coefficients(
        velocity_b,
        normals_b,
        gas_temperature,
        wall_temperature,
        accommodation,
        molecular_mass_amu,
    )
    vhat = velocity_b / speed
    for k in range(count):
        gamma = normals_b[k, 0] * vhat[0] + normals_b[k, 1] * vhat[1] + normals_b[k, 2] * vhat[2]
        ell = math.sqrt(max(0.0, 1.0 - gamma * gamma))
        safe_ell = ell if ell > 0.0 else 1.0
        pressure = 0.5 * density * speed * speed * areas[k]
        for j in range(3):
            lift_direction = (gamma * vhat[j] - normals_b[k, j]) / safe_ell
            forces[k, j] = pressure * (-drag[k] * vhat[j] + lift[k] * lift_direction)
    return forces


@njit(cache=True, nogil=True)
def sentman_drag_force(
    velocity_relative_i: np.ndarray,
    q_b_from_i: np.ndarray,
    density: float,
    normals_b: np.ndarray,
    areas: np.ndarray,
    gas_temperature: float,
    wall_temperature: float,
    accommodation: float,
    molecular_mass_amu: float,
) -> np.ndarray:
    r"""Return the Sentman aerodynamic force in inertial coordinates [N].

    :param velocity_relative_i: Spacecraft velocity relative to the atmosphere in inertial coordinates [m/s].
    :type velocity_relative_i: np.ndarray
    :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
    :type q_b_from_i: np.ndarray
    :param density: Atmospheric mass density [kg/m^3].
    :type density: float
    :param normals_b: Unit outward panel normals in body coordinates, shape (N, 3).
    :type normals_b: np.ndarray
    :param areas: Panel surface areas [m^2], shape (N,).
    :type areas: np.ndarray
    :param gas_temperature: Free-stream gas temperature [K].
    :type gas_temperature: float
    :param wall_temperature: Panel temperature [K].
    :type wall_temperature: float
    :param accommodation: Energy accommodation coefficient in [0, 1].
    :type accommodation: float
    :param molecular_mass_amu: Mean molecular mass of the gas [amu].
    :type molecular_mass_amu: float

    :return: Aerodynamic force in inertial coordinates [N].
    :rtype: np.ndarray
    """
    velocity_b = inertial_to_body(velocity_relative_i, q_b_from_i)
    forces = sentman_face_forces(
        velocity_b,
        density,
        normals_b,
        areas,
        gas_temperature,
        wall_temperature,
        accommodation,
        molecular_mass_amu,
    )
    force_b = np.zeros(3)
    for k in range(forces.shape[0]):
        force_b += forces[k]
    return body_to_inertial(force_b, q_b_from_i)


@njit(cache=True, nogil=True)
def sentman_drag_with_rot(
    velocity_relative_i: np.ndarray,
    rot: np.ndarray,
    density: float,
    normals_b: np.ndarray,
    arms_b: np.ndarray,
    areas: np.ndarray,
    gas_temperature: float,
    wall_temperature: float,
    accommodation: float,
    molecular_mass_amu: float,
    compute_force: bool,
    compute_torque: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return Sentman aerodynamic inertial force and body torque using a precomputed DCM."""
    if compute_torque and len(arms_b) != len(areas):
        raise ValueError("panel arrays must have matching row counts")
    velocity_b = rot @ velocity_relative_i
    forces = sentman_face_forces(
        velocity_b,
        density,
        normals_b,
        areas,
        gas_temperature,
        wall_temperature,
        accommodation,
        molecular_mass_amu,
    )
    force_b = np.zeros(3)
    torque_b = np.zeros(3)
    for k in range(forces.shape[0]):
        if compute_force:
            force_b += forces[k]
        if compute_torque:
            torque_b += np.cross(arms_b[k], forces[k])
    force_i = rot.T @ force_b if compute_force else np.zeros(3)
    return force_i, torque_b


@njit(cache=True, nogil=True)
def sentman_drag_torque(
    velocity_relative_i: np.ndarray,
    q_b_from_i: np.ndarray,
    density: float,
    normals_b: np.ndarray,
    arms_b: np.ndarray,
    areas: np.ndarray,
    gas_temperature: float,
    wall_temperature: float,
    accommodation: float,
    molecular_mass_amu: float,
) -> np.ndarray:
    r"""Return the Sentman aerodynamic torque about the center of mass in body coordinates [N m].

    :param velocity_relative_i: Spacecraft velocity relative to the atmosphere in inertial coordinates [m/s].
    :type velocity_relative_i: np.ndarray
    :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
    :type q_b_from_i: np.ndarray
    :param density: Atmospheric mass density [kg/m^3].
    :type density: float
    :param normals_b: Unit outward panel normals in body coordinates, shape (N, 3).
    :type normals_b: np.ndarray
    :param arms_b: Panel center-of-pressure moment arms in body coordinates [m], shape (N, 3).
    :type arms_b: np.ndarray
    :param areas: Panel surface areas [m^2], shape (N,).
    :type areas: np.ndarray
    :param gas_temperature: Free-stream gas temperature [K].
    :type gas_temperature: float
    :param wall_temperature: Panel temperature [K].
    :type wall_temperature: float
    :param accommodation: Energy accommodation coefficient in [0, 1].
    :type accommodation: float
    :param molecular_mass_amu: Mean molecular mass of the gas [amu].
    :type molecular_mass_amu: float

    :return: Aerodynamic torque in body coordinates [N m].
    :rtype: np.ndarray
    """
    if len(arms_b) != len(areas):
        raise ValueError("panel arrays must have matching row counts")
    velocity_b = inertial_to_body(velocity_relative_i, q_b_from_i)
    forces = sentman_face_forces(
        velocity_b,
        density,
        normals_b,
        areas,
        gas_temperature,
        wall_temperature,
        accommodation,
        molecular_mass_amu,
    )
    torque_b = np.zeros(3)
    for k in range(forces.shape[0]):
        torque_b += np.cross(arms_b[k], forces[k])
    return torque_b


def validate_sentman_parameters(
    gas_temperature: float,
    wall_temperature: float,
    accommodation: float,
    molecular_mass_amu: float,
) -> tuple[float, float, float, float]:
    """Check the gas-surface parameters and return them as floats.

    :raises ValueError: If a value is not finite, the accommodation is outside
        [0, 1], the gas temperature or molecular mass is not positive, or the
        wall temperature is negative.
    """
    values = tuple(
        float(v) for v in (gas_temperature, wall_temperature, accommodation, molecular_mass_amu)
    )
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Sentman parameters must be finite")
    t_inf, t_wall, alpha, m_amu = values
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("accommodation must be between 0 and 1")
    if t_inf <= 0.0 or t_wall < 0.0 or m_amu <= 0.0:
        raise ValueError(
            "gas_temperature and molecular_mass_amu must be positive, wall_temperature non-negative"
        )
    return t_inf, t_wall, alpha, m_amu


class _SentmanDragBase:
    def __init__(
        self,
        geometry: SatelliteGeometry,
        gas_temperature: float = 900.0,
        wall_temperature: float = 300.0,
        accommodation: float = 0.93,
        molecular_mass_amu: float = 16.0,
    ) -> None:
        (
            self.gas_temperature,
            self.wall_temperature,
            self.accommodation,
            self.molecular_mass_amu,
        ) = validate_sentman_parameters(
            gas_temperature, wall_temperature, accommodation, molecular_mass_amu
        )
        self.normals_b, self.arms_b, self.areas, _ = prepare_panels(geometry)

    def speed_ratio(self, speed: float) -> float:
        r"""Return the speed ratio :math:`S` for a flow speed in m/s."""
        return sentman_speed_ratio(float(speed), self.gas_temperature, self.molecular_mass_amu)

    def reemission_ratio(self, speed: float) -> float:
        r"""Return :math:`v_{re}/V` for a flow speed in m/s."""
        return sentman_reemission_ratio(
            float(speed),
            self.wall_temperature,
            self.accommodation,
            self.molecular_mass_amu,
        )

    def face_coefficients(self, velocity_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r"""Return per-panel :math:`(C_D, C_L)` for a body-frame relative velocity [m/s]."""
        return sentman_drag_coefficients(
            np.asarray(velocity_b, dtype=np.float64).reshape(3),
            self.normals_b,
            self.gas_temperature,
            self.wall_temperature,
            self.accommodation,
            self.molecular_mass_amu,
        )

    def face_forces(self, velocity_b: np.ndarray, density: float) -> np.ndarray:
        r"""Return the force on every panel in body coordinates [N], shape (N, 3)."""
        return sentman_face_forces(
            np.asarray(velocity_b, dtype=np.float64).reshape(3),
            float(density),
            self.normals_b,
            self.areas,
            self.gas_temperature,
            self.wall_temperature,
            self.accommodation,
            self.molecular_mass_amu,
        )

    @staticmethod
    def _flow(
        position_i: np.ndarray,
        velocity_i: np.ndarray,
        epoch_jd: float,
        environment: Environment,
    ) -> tuple[np.ndarray, float]:
        if environment.atmosphere is None:
            raise ValueError("drag requires environment.atmosphere")
        position_i = np.asarray(position_i, dtype=np.float64)
        density = environment.atmosphere.density(position_i, epoch_jd)
        atmosphere_velocity = environment.atmosphere.velocity(position_i, epoch_jd)
        return np.asarray(velocity_i, dtype=np.float64) - atmosphere_velocity, density


class SentmanDragForceModel(_SentmanDragBase):
    r"""Sentman free-molecular aerodynamic force model.

    :param geometry: Satellite geometry; the panel normals, centroids and areas are used and ``cd`` is ignored.
    :type geometry: SatelliteGeometry
    :param gas_temperature: Free-stream gas temperature [K]; sets the speed ratio.
    :type gas_temperature: float
    :param wall_temperature: Panel temperature for the re-emitted molecules [K].
    :type wall_temperature: float
    :param accommodation: Energy accommodation coefficient, 0 to 1 (0.93 is a common LEO value, Moe & Moe 2005).
    :type accommodation: float
    :param molecular_mass_amu: Mean molecular mass of the gas [amu]; 16 for atomic oxygen.
    :type molecular_mass_amu: float
    """

    def evaluate(
        self,
        position_i: np.ndarray,
        velocity_i: np.ndarray,
        q_b_from_i: np.ndarray,
        epoch_jd: float,
        environment: Environment,
    ) -> np.ndarray:
        r"""Evaluate the aerodynamic force in inertial coordinates [N].

        :param position_i: Spacecraft inertial position [m].
        :type position_i: np.ndarray
        :param velocity_i: Spacecraft inertial velocity [m/s].
        :type velocity_i: np.ndarray
        :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
        :type q_b_from_i: np.ndarray
        :param epoch_jd: Epoch in Julian days.
        :type epoch_jd: float
        :param environment: Environment providing the atmosphere model.
        :type environment: Environment

        :return: Aerodynamic force in inertial coordinates [N].
        :rtype: np.ndarray
        """
        relative_velocity, density = self._flow(position_i, velocity_i, epoch_jd, environment)
        return sentman_drag_force(
            relative_velocity,
            np.asarray(q_b_from_i, dtype=np.float64),
            density,
            self.normals_b,
            self.areas,
            self.gas_temperature,
            self.wall_temperature,
            self.accommodation,
            self.molecular_mass_amu,
        )


class SentmanDragTorqueModel(_SentmanDragBase):
    r"""Sentman free-molecular aerodynamic torque model.

    Takes the same arguments as :class:`SentmanDragForceModel`.
    """

    def evaluate(
        self,
        position_i: np.ndarray,
        velocity_i: np.ndarray,
        q_b_from_i: np.ndarray,
        epoch_jd: float,
        environment: Environment,
    ) -> np.ndarray:
        r"""Evaluate the aerodynamic torque in body coordinates [N m].

        :param position_i: Spacecraft inertial position [m].
        :type position_i: np.ndarray
        :param velocity_i: Spacecraft inertial velocity [m/s].
        :type velocity_i: np.ndarray
        :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
        :type q_b_from_i: np.ndarray
        :param epoch_jd: Epoch in Julian days.
        :type epoch_jd: float
        :param environment: Environment providing the atmosphere model.
        :type environment: Environment

        :return: Aerodynamic torque in body coordinates [N m].
        :rtype: np.ndarray
        """
        relative_velocity, density = self._flow(position_i, velocity_i, epoch_jd, environment)
        return sentman_drag_torque(
            relative_velocity,
            np.asarray(q_b_from_i, dtype=np.float64),
            density,
            self.normals_b,
            self.arms_b,
            self.areas,
            self.gas_temperature,
            self.wall_temperature,
            self.accommodation,
            self.molecular_mass_amu,
        )
