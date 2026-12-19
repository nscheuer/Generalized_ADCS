"""SGP4/SDP4 orbital propagation from two-line element sets, in Numba.

The kernel is a port of Vallado et al. (2006), "Revisiting Spacetrack Report
#3", AIAA 2006-6753 (WGS-72 constants, improved operation mode, near-Earth
SGP4 and deep-space SDP4).  Output is converted from TEME to GCRF with the
package's frame model.
"""

import math
import warnings

import numpy as np
from numba import njit

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.helpers.math.time._time_grid import split_duration
from GenADCS.backends.python.propagation.coupled_propagators._state_layout import (
    pack_state,
)
from GenADCS.backends.python.state import OrbitalState, State
from GenADCS.backends.shared import _runtime_spec as layout
from GenADCS.backends.shared._sgp4_time import advance_epoch, start_epoch

from ._sgp4_kernel import (
    EPOCH_JD,
    INIT_ERROR,
    error_message,
    sgp4_gcrf_tsince,
)
from ._tle import (
    EARTH_MU,
    average_bstar,
    fit_tle_lines,
    parse_tle,
    tle_record,
    warn_if_fit_failed,
)


@njit(cache=True, nogil=True)
def _integrate_sgp4(
    y: np.ndarray,
    record: np.ndarray,
    initial_jd: float,
    residual_s: float,
    dt: float,
    tf: float,
    total_steps: int,
    record_every: int,
    output: np.ndarray,
) -> int:
    """Evaluate SGP4 at every step inside one Numba call; return an error code."""
    offset_min = (initial_jd - record[EPOCH_JD]) * 1440.0
    for completed in range(1, total_steps + 1):
        elapsed = residual_s + (tf if completed == total_steps else completed * dt)
        err, position, velocity = sgp4_gcrf_tsince(
            record, offset_min + elapsed / 60.0, initial_jd + elapsed / 86400.0
        )
        if err != 0:
            return err
        y[layout.POSITION] = position
        y[layout.VELOCITY] = velocity
        if completed % record_every == 0:
            output[completed // record_every] = y
        elif completed == total_steps:
            output[-1] = y
    return 0


_SGP4_ORBIT_FORCES = {
    "ZonalForceModel": "zonal gravity terms",
    "ProjectedAreaSRPForceModel": "an SRP force",
    "LunisolarForceModel": "a third-body force",
}
_DRAG_MODELS = ("ProjectedAreaDragForceModel", "ProjectedAreaDragTorqueModel")


def _check_standalone_dynamics(dynamics: DynamicsConfig) -> bool:
    """Apply simulate()'s SGP4 force rule to ``dynamics``; return whether it holds a drag model.

    Zonal, SRP and third-body forces raise, as in :func:`simulate`; a drag
    force or torque model is accepted.  Thrusters live on the satellite,
    which ``integrate``/``step`` do not receive.
    """
    for model in dynamics.forces:
        name = type(model).__name__
        if name in _DRAG_MODELS or (
            name == "ZonalForceModel" and not np.any(np.asarray(model.zonal_coefficients) != 0.0)
        ):
            continue
        raise ValueError(
            "SGP4 includes its own WGS-72 J2-J4 gravity and B* drag; it cannot apply "
            + _SGP4_ORBIT_FORCES.get(name, f"the force model {name}")
        )
    return any(type(m).__name__ in _DRAG_MODELS for m in (*dynamics.forces, *dynamics.torques))


class SGP4OrbitalPropagator:
    r"""SGP4/SDP4 orbital propagator from a two-line element set (TLE).

    Each ``step`` carries the Julian date's rounding error on the returned
    orbit. Pass that state directly to the next ``step`` or ``integrate``
    to retain sub-tick precision. Rebuilding from ``julian_date`` alone
    starts at the rounded epoch.

    Positions and velocities are GCRF metres and
    metres per second; SGP4's TEME output is rotated with the package's
    IAU-76/80 frame model.  SGP4 includes its own WGS-72 :math:`J_2`-:math:`J_4`
    gravity and B* drag, so it runs only in the split :class:`Solver`, and
    zonal, SRP, third-body and thrust forces are rejected; a drag model is
    used only as the B* source.

    Without ``tle``, a TLE is fitted to the initial orbital state when the
    propagator is first used, as GenADCS 0.2.2's ``SGP4Orbit`` did: a
    fixed-point iteration on the mean elements until SGP4 at the epoch
    reproduces the initial position within ``fit_tol_m``.  B* is then
    ``bstar``, or, in :func:`simulate`, derived from the satellite geometry
    when the dynamics hold a drag force or drag torque model (see
    :func:`average_bstar`), otherwise 0 with a warning.  Standalone
    ``integrate``/``step`` apply the same force rule but have no satellite
    mass, so they use ``bstar`` or 0 with a warning.

    :param dt: Integration time step in seconds.
    :type dt: float
    :param tle: Optional two-line element tuple ``(line1, line2)``.
    :type tle: tuple[str, str] | None
    :param bstar: B* in inverse Earth radii for the fitted TLE.  Only valid
        without ``tle``; a given TLE carries its own B*.
    :type bstar: float | None
    :param fit_iterations: Maximum fixed-point passes of the TLE fit.
    :type fit_iterations: int
    :param fit_tol_m: Position residual at the epoch, in metres, below which
        the fit stops.
    :type fit_tol_m: float

    After binding, ``tle``, ``bstar``, ``fit_residual_m`` and ``fit_passes``
    describe the TLE in use (the fit attributes are ``None`` for a given TLE).
    """

    def __init__(
        self,
        dt: float,
        tle: tuple[str, str] | None = None,
        *,
        bstar: float | None = None,
        fit_iterations: int = 20,
        fit_tol_m: float = 20.0,
    ) -> None:
        self.dt = float(dt)
        if not math.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be finite and positive seconds")
        if isinstance(fit_iterations, bool) or not isinstance(fit_iterations, int) or fit_iterations < 1:
            raise ValueError("fit_iterations must be a positive integer")
        self.fit_iterations = fit_iterations
        self.fit_tol_m = float(fit_tol_m)
        if not math.isfinite(self.fit_tol_m) or self.fit_tol_m <= 0.0:
            raise ValueError("fit_tol_m must be finite and positive")
        self.fit_residual_m: float | None = None
        self.fit_passes: int | None = None
        self._record: np.ndarray | None = None
        if tle is not None:
            if bstar is not None:
                raise ValueError(
                    "bstar applies only to a fitted TLE; a given TLE carries its own B*"
                )
            line1, line2 = tle
            elements = parse_tle(line1, line2)
            self.tle: tuple[str, str] | None = (line1, line2)
            self.bstar: float | None = elements["bstar"]
            self._record = self._checked_record(line1, line2)
        else:
            self.tle = None
            self.bstar = None if bstar is None else float(bstar)
            if self.bstar is not None and not math.isfinite(self.bstar):
                raise ValueError("bstar must be finite")
        self._bstar_argument = self.bstar
        self._fitted = tle is None

    @staticmethod
    def _checked_record(line1: str, line2: str) -> np.ndarray:
        record, _ = tle_record(line1, line2)
        code = int(record[INIT_ERROR])
        if code != 0:
            raise ValueError(f"TLE cannot be propagated: {error_message(code)}")
        return record

    @property
    def epoch_jd(self) -> float | None:
        """UTC Julian date of the TLE epoch, once a TLE is bound."""
        return None if self._record is None else float(self._record[EPOCH_JD])

    def bind(self, orbit: OrbitalState, bstar: float | None = None) -> np.ndarray:
        """Return the SGP4 record, fitting a TLE to ``orbit`` if none is set.

        A fit is redone whenever the propagator was built without ``tle``.
        ``bstar`` is used when the constructor received none; with neither,
        B* is 0 and a warning says that SGP4 then models no decay.
        """
        if not self._fitted:
            assert self._record is not None
            return self._record
        value = self._bstar_argument if self._bstar_argument is not None else bstar
        if value is None:
            warnings.warn(
                "SGP4OrbitalPropagator: no bstar and no drag force or torque model, so "
                "B* is set to 0 (no drag decay). Pass bstar= to set it explicitly.",
                stacklevel=3,
            )
            value = 0.0
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("bstar must be finite")
        lines, residual, passes = fit_tle_lines(
            orbit.position, orbit.velocity, orbit.julian_date, value,
            self.fit_iterations, self.fit_tol_m, EARTH_MU,
            residual_s=start_epoch(orbit)[1],
        )
        warn_if_fit_failed(residual, passes, orbit.position, self.fit_tol_m)
        self.tle = lines
        self.bstar = value
        self.fit_residual_m = residual
        self.fit_passes = passes
        self._record = self._checked_record(*lines)
        return self._record

    def _bind_standalone(self, orbit: OrbitalState, dynamics: DynamicsConfig) -> np.ndarray:
        """Bind for ``integrate``/``step``, which have no satellite mass for B*."""
        if _check_standalone_dynamics(dynamics) and self._fitted and self._bstar_argument is None:
            warnings.warn(
                "SGP4OrbitalPropagator: integrate/step cannot derive B* from the drag "
                "model without the satellite mass, so B* is set to 0. Pass bstar= or "
                "use simulate().",
                stacklevel=3,
            )
            return self.bind(orbit, 0.0)
        return self.bind(orbit)

    def integrate(
        self,
        state: State,
        environment: Environment,
        dynamics: DynamicsConfig,
        tf: float,
        record_every: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return elapsed seconds and packed states; every step runs in Numba.

        The first row is SGP4 at the initial epoch, which differs from
        ``state`` by the fit residual (or by the TLE's own state).
        """
        tf = float(tf)
        if not math.isfinite(tf) or tf < 0.0:
            raise ValueError("tf must be finite and nonnegative seconds")
        if (
            isinstance(record_every, bool)
            or not isinstance(record_every, int)
            or record_every < 1
        ):
            raise ValueError("record_every must be a positive integer")
        record = self._bind_standalone(state.orbit, dynamics)
        y = pack_state(state, state.internal.wheel_momentum.size)
        jd, residual_s = start_epoch(state.orbit)
        self._overwrite_orbit(y, record, jd, residual_s)
        full_steps, remainder = split_duration(tf, self.dt)
        total_steps = full_steps + int(remainder > 0.0)
        sampled_steps = np.arange(0, total_steps + 1, record_every, dtype=np.int64)
        elapsed = np.minimum(sampled_steps.astype(np.float64) * self.dt, tf)
        if sampled_steps[-1] != total_steps:
            elapsed = np.append(elapsed, tf)
        else:
            elapsed[-1] = tf
        output = np.empty((elapsed.size, y.size), dtype=np.float64)
        output[0] = y
        if total_steps:
            code = _integrate_sgp4(
                y, record, jd, residual_s, self.dt, tf, total_steps, record_every, output
            )
            if code:
                raise ValueError(error_message(code))
        return elapsed, output

    @staticmethod
    def _overwrite_orbit(
        y: np.ndarray, record: np.ndarray, jd: float, residual_s: float
    ) -> None:
        offset = (jd - record[EPOCH_JD]) * 1440.0
        code, position, velocity = sgp4_gcrf_tsince(record, offset + residual_s / 60.0, jd)
        if code:
            raise ValueError(error_message(code))
        y[layout.POSITION] = position
        y[layout.VELOCITY] = velocity

    def step(
        self, state: State, environment: Environment, dynamics: DynamicsConfig
    ) -> State:
        """Advance the orbit by ``dt`` while carrying attitude and wheel state forward.

        Without ``tle`` the first call fits a TLE to ``state.orbit`` and later
        calls reuse it.
        """
        _check_standalone_dynamics(dynamics)
        if self._record is None:
            self._bind_standalone(state.orbit, dynamics)
        record = self._record
        assert record is not None
        initial_jd, residual_s = start_epoch(state.orbit)
        elapsed = residual_s + self.dt
        epoch = advance_epoch(initial_jd, elapsed)
        offset = (initial_jd - record[EPOCH_JD]) * 1440.0
        code, position, velocity = sgp4_gcrf_tsince(
            record, offset + elapsed / 60.0, epoch[0]
        )
        if code:
            raise ValueError(error_message(code))
        orbit = OrbitalState.from_cartesian(position, velocity, epoch[0], state.orbit.ephemeris)
        orbit._sgp4_epoch = epoch
        return State(state.attitude, orbit, state.internal)


def bstar_from_dynamics(satellite: object, dynamics: DynamicsConfig) -> float | None:
    r"""B* from the dynamics' drag model and the satellite mass, else ``None``.

    A drag force or a drag torque model qualifies (0.2.2 took B* from its drag
    torque disturbance); both carry the same panels.  Their areas and drag
    coefficients give the isotropic attitude average
    :math:`\tfrac14\sum_i C_{D,i}A_i` (see :func:`average_bstar`).
    """
    from GenADCS.backends.python.dynamics.drag_model.projected_area import (
        ProjectedAreaDragForceModel,
        ProjectedAreaDragTorqueModel,
    )

    drag_models = (ProjectedAreaDragForceModel, ProjectedAreaDragTorqueModel)
    model = next(
        (m for m in (*dynamics.forces, *dynamics.torques) if isinstance(m, drag_models)),
        None,
    )
    if model is None:
        return None
    return float(
        average_bstar(
            np.asarray(model.areas, dtype=np.float64),
            np.asarray(model.drag_coefficients, dtype=np.float64),
            float(satellite.geometry.mass),
        )
    )


def fit_tle(
    orbit: OrbitalState,
    bstar: float = 0.0,
    fit_iterations: int = 20,
    fit_tol_m: float = 20.0,
) -> tuple[tuple[str, str], float, int]:
    """Fit a TLE to ``orbit`` at its epoch.

    :return: ``((line1, line2), residual_m, passes)``, where ``residual_m`` is
        the distance between SGP4 at the epoch and ``orbit.position``.
    """
    return fit_tle_lines(
        orbit.position, orbit.velocity, orbit.julian_date, float(bstar),
        fit_iterations, float(fit_tol_m), EARTH_MU,
        residual_s=start_epoch(orbit)[1],
    )


__all__ = ["SGP4OrbitalPropagator", "average_bstar", "bstar_from_dynamics", "fit_tle"]
