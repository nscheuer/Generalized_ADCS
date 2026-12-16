from dataclasses import dataclass

from GenADCS.backends.python.propagation import (
    RK4AttitudePropagator,
    ReferenceAttitudePropagator,
)


@dataclass(slots=True)
class AttitudeSolver:
    r"""Wrapper around an attitude propagator for split-mode simulation.

    :param propagator: Attitude propagator instance.
    :type propagator: RK4AttitudePropagator | ReferenceAttitudePropagator

    """
    propagator: RK4AttitudePropagator | ReferenceAttitudePropagator

    @property
    def dt(self) -> float:
        r"""Return the propagator time step in seconds.

        :return: Time step in seconds.
        :rtype: float

        """
        return self.propagator.dt
