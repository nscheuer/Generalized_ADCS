from dataclasses import dataclass

from GenADCS.backends.python.propagation import (
    KeplerianOrbitalPropagator,
    SGP4OrbitalPropagator,
)


@dataclass(slots=True)
class OrbitalSolver:
    r"""Wrapper around an orbital propagator for split-mode simulation.

    :param propagator: Orbital propagator instance.
    :type propagator: KeplerianOrbitalPropagator | SGP4OrbitalPropagator

    """
    propagator: KeplerianOrbitalPropagator | SGP4OrbitalPropagator

    @property
    def dt(self) -> float:
        r"""Return the propagator time step in seconds.

        :return: Time step in seconds.
        :rtype: float

        """
        return self.propagator.dt
