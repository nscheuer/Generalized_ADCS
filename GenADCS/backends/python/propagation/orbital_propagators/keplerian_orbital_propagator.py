"""Keplerian two-body propagation using a Numba universal-variable kernel."""

import math

import numpy as np
from numba import njit

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.helpers.math.kepler import keplerian_step
from GenADCS.backends.python.propagation.coupled_propagators._state_layout import (
    pack_state,
)
from GenADCS.backends.python.state import OrbitalState, State


@njit(cache=True, nogil=True)
def _integrate_keplerian(
    y: np.ndarray,
    mu: float,
    dt: float,
    full_steps: int,
    remainder: float,
    record_every: int,
    output: np.ndarray,
) -> None:
    """Run all two-body steps and record samples inside one Numba call."""
    total_steps = full_steps + int(remainder > 0.0)
    for row in range(total_steps):
        step_dt = remainder if row == full_steps else dt
        position, velocity = keplerian_step(y[7:10], y[10:13], mu, step_dt)
        y[7:10] = position
        y[10:13] = velocity
        completed = row + 1
        if completed % record_every == 0:
            output[completed // record_every] = y
        elif completed == total_steps:
            output[-1] = y


class KeplerianOrbitalPropagator:
    r"""Two-body Keplerian orbital propagator using universal variables.

    :param dt: Integration time step in seconds.
    :type dt: float

    """
    def __init__(self, dt: float) -> None:
        self.dt = float(dt)
        if not math.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be finite and positive seconds")

    def integrate(
        self,
        state: State,
        environment: Environment,
        dynamics: DynamicsConfig,
        tf: float,
        record_every: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return elapsed seconds and packed states; every step runs in Numba."""
        tf = float(tf)
        if not math.isfinite(tf) or tf < 0.0:
            raise ValueError("tf must be finite and nonnegative seconds")
        if (
            isinstance(record_every, bool)
            or not isinstance(record_every, int)
            or record_every < 1
        ):
            raise ValueError("record_every must be a positive integer")
        mu = float(environment.planetary_body.gravitational_parameter)
        if not math.isfinite(mu) or mu <= 0.0:
            raise ValueError("gravitational parameter must be finite and positive")
        y = pack_state(state, state.internal.wheel_momentum.size)
        full_steps = math.floor(tf / self.dt)
        remainder = tf - full_steps * self.dt
        if remainder <= 1e-12 * max(1.0, tf):
            remainder = 0.0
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
            _integrate_keplerian(
                y, mu, self.dt, full_steps, remainder, record_every, output
            )
        return elapsed, output

    def step(
        self, state: State, environment: Environment, dynamics: DynamicsConfig
    ) -> State:
        """Advance the orbit while carrying attitude and wheel state forward."""
        mu = float(environment.planetary_body.gravitational_parameter)
        if not math.isfinite(mu) or mu <= 0.0:
            raise ValueError("gravitational parameter must be finite and positive")
        position, velocity = keplerian_step(
            state.orbit.position, state.orbit.velocity, mu, self.dt
        )
        orbit = OrbitalState.from_cartesian(
            position,
            velocity,
            state.orbit.julian_date + self.dt / 86400.0,
            state.orbit.ephemeris,
        )
        return State(state.attitude, orbit, state.internal)
