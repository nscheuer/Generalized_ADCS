from dataclasses import dataclass

from GenADCS.backends.python.propagation import (
    AdaptiveRK45AttitudePropagator,
    RK4AttitudePropagator,
    ReferenceAttitudePropagator,
)


@dataclass(slots=True)
class AttitudeSolver:
    r"""Wrapper around an attitude propagator for split-mode simulation.

    :param propagator: Attitude propagator instance.
    :type propagator: RK4AttitudePropagator | AdaptiveRK45AttitudePropagator | ReferenceAttitudePropagator

    """
    propagator: RK4AttitudePropagator | AdaptiveRK45AttitudePropagator | ReferenceAttitudePropagator

    @property
    def dt(self) -> float:
        r"""Return the propagator time step in seconds.

        :return: Time step in seconds.
        :rtype: float

        """
        return self.propagator.dt
