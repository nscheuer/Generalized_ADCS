"""Rust SGP4/SDP4 orbital propagation from two-line element sets.

The kernel, TLE parsing/formatting and the TLE fit run natively in Rust (port
of Vallado et al. 2006, AIAA 2006-6753); this module only validates
arguments and converts states.
"""
import math
import warnings

import numpy as np

from GenADCS.backends.rust.propagation.coupled_propagators._coupled import (
    SGP4OrbitPropagator as _NativePropagator,
)
from GenADCS.backends.rust.propagation.coupled_propagators._coupled import average_bstar as _average_bstar
from GenADCS.backends.rust.propagation.coupled_propagators._coupled import fit_tle as _fit_tle
from GenADCS.backends.rust.propagation.coupled_propagators._coupled import parse_tle
from GenADCS.backends.rust.propagation.coupled_propagators._state_layout import pack_state
from GenADCS.backends.rust.state import OrbitalState, State
from GenADCS.backends.shared._sgp4_time import advance_epoch, start_epoch
from GenADCS.backends.shared import _runtime_spec as layout


def average_bstar(areas, drag_coefficients, mass):
    r"""B* from the isotropic attitude average of the panel drag areas.

    :math:`B^* = \tfrac12\rho_0\,\tfrac14\sum_i C_{D,i}A_i / m` with
    :math:`\rho_0 = 0.15696615\ \mathrm{kg\,m^{-2}\,ER^{-1}}`.
    """
    return float(_average_bstar(np.asarray(areas, dtype=float).tolist(),
                                np.asarray(drag_coefficients, dtype=float).tolist(), float(mass)))


def fit_tle(orbit, bstar=0.0, fit_iterations=20, fit_tol_m=20.0):
    """Fit a TLE to ``orbit`` at its epoch; return ``((line1, line2), residual_m, passes)``."""
    if isinstance(fit_iterations, bool) or not isinstance(fit_iterations, int):
        raise ValueError("fit_iterations must be a positive integer")
    lines, residual, passes = _fit_tle(
        np.asarray(orbit.position, dtype=float).tolist(),
        np.asarray(orbit.velocity, dtype=float).tolist(),
        float(orbit.julian_date), float(bstar), fit_iterations, float(fit_tol_m),
        start_epoch(orbit)[1],
    )
    return tuple(lines), float(residual), int(passes)


def _warn_if_fit_failed(residual_m, passes, position, tol_m):
    limit_m = max(tol_m, float(np.linalg.norm(position)) * math.radians(1.0e-4))
    if residual_m > limit_m:
        warnings.warn(
            f"SGP4OrbitalPropagator: the TLE fit reproduces the initial position only "
            f"to {residual_m:.0f} m after {passes} passes (limit {limit_m:.0f} m). The "
            "SGP4 trajectory starts from the fitted TLE, not from the initial state; "
            "check fit_residual_m or raise fit_iterations.",
            stacklevel=3,
        )


def _packed(state):
    wheels = np.asarray(state.internal.wheel_momentum).size
    return np.asarray(pack_state(state, wheels), dtype=float).tolist()


_SGP4_ORBIT_FORCES = {
    "ZonalForceModel": "zonal gravity terms",
    "ProjectedAreaSRPForceModel": "an SRP force",
    "LunisolarForceModel": "a third-body force",
}
_DRAG_MODELS = ("ProjectedAreaDragForceModel", "ProjectedAreaDragTorqueModel")


def _check_standalone_dynamics(dynamics):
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
    """SGP4/SDP4 orbital propagator from a TLE; same contract as the Python backend.

    Without ``tle`` a TLE is fitted to the initial orbital state on first use.
    """

    def __init__(self, dt, tle=None, *, bstar=None, fit_iterations=20, fit_tol_m=20.0):
        self.dt = float(dt)
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive seconds")
        if isinstance(fit_iterations, bool) or not isinstance(fit_iterations, int) or fit_iterations < 1:
            raise ValueError("fit_iterations must be a positive integer")
        self.fit_iterations = fit_iterations
        self.fit_tol_m = float(fit_tol_m)
        if not math.isfinite(self.fit_tol_m) or self.fit_tol_m <= 0:
            raise ValueError("fit_tol_m must be finite and positive")
        self.fit_residual_m = None
        self.fit_passes = None
        self._native = None
        if tle is not None:
            if bstar is not None:
                raise ValueError("bstar applies only to a fitted TLE; a given TLE carries its own B*")
            line1, line2 = tle
            self.tle = (line1, line2)
            self.bstar = parse_tle(line1, line2)["bstar"]
            self._native = _NativePropagator(self.dt, line1, line2)
        else:
            self.tle = None
            self.bstar = None if bstar is None else float(bstar)
            if self.bstar is not None and not math.isfinite(self.bstar):
                raise ValueError("bstar must be finite")
        self._bstar_argument = self.bstar
        self._fitted = tle is None

    @property
    def epoch_jd(self):
        """UTC Julian date of the TLE epoch, once a TLE is bound."""
        return None if self._native is None else float(self._native.epoch_jd)

    def bind(self, orbit, bstar=None):
        """Return the TLE lines, fitting them to ``orbit`` if none is set."""
        if not self._fitted:
            return self.tle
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
        lines, residual, passes = fit_tle(orbit, value, self.fit_iterations, self.fit_tol_m)
        _warn_if_fit_failed(residual, passes, orbit.position, self.fit_tol_m)
        self.tle, self.bstar = lines, value
        self.fit_residual_m, self.fit_passes = residual, passes
        self._native = _NativePropagator(self.dt, *lines)
        return self.tle

    def _bind_standalone(self, orbit, dynamics):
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

    def integrate(self, state, environment, dynamics, tf, record_every=1):
        if isinstance(record_every, bool) or not isinstance(record_every, int) or record_every < 1:
            raise ValueError("record_every must be a positive integer")
        self._bind_standalone(state.orbit, dynamics)
        jd, residual_s = start_epoch(state.orbit)
        times, values = self._native.integrate(
            _packed(state), jd, float(tf), record_every, residual_s
        )
        return np.asarray(times, dtype=float), np.asarray(values, dtype=float)

    def step(self, state, environment, dynamics):
        _check_standalone_dynamics(dynamics)
        if self._native is None:
            self._bind_standalone(state.orbit, dynamics)
        jd, residual_s = start_epoch(state.orbit)
        y = self._native.step(_packed(state), jd, residual_s)
        epoch = advance_epoch(jd, residual_s + self._native.dt)
        orbit = OrbitalState.from_cartesian(
            np.asarray(y[layout.POSITION]),
            np.asarray(y[layout.VELOCITY]),
            epoch[0],
            state.orbit.ephemeris,
        )
        orbit._sgp4_epoch = epoch
        return State(state.attitude, orbit, state.internal)
