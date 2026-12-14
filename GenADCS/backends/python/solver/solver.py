import math
from dataclasses import dataclass, field

from GenADCS.backends.python.config.dynamics_config import DynamicsConfig

from .attitude_solver import AttitudeSolver
from .coupled_solver import CoupledSolver
from .orbital_solver import OrbitalSolver

DYNAMICS_NOT_USED = (
    "Solver.dynamics is not used by simulate(): pass the DynamicsConfig with the "
    "force and torque models as the dynamics argument of simulate()"
)


def require_unused_dynamics(value: object) -> None:
    """Raise unless ``value`` is ``None`` or holds no force or torque model."""
    if value is None:
        return
    forces = getattr(value, "forces", None)
    torques = getattr(value, "torques", None)
    if forces is None or torques is None:
        raise TypeError("dynamics must be a DynamicsConfig or None")
    if len(forces) != 0 or len(torques) != 0:
        raise ValueError(DYNAMICS_NOT_USED)


@dataclass(slots=True)
class Solver:
    r"""Top-level simulation solver configuration.

    Supports either a coupled propagator or a split orbital + attitude
    propagator pair with matching time steps.

    :param dynamics: Kept for compatibility and not used: ``simulate()`` takes
        its force and torque models from its own ``dynamics`` argument. It must
        hold no model (an empty ``DynamicsConfig``, the default, or ``None``);
        a configuration with a force or torque model raises ``ValueError``,
        on construction and on assignment.
    :type dynamics: DynamicsConfig | None
    :param orbital: Optional orbital solver for split propagation.
    :type orbital: OrbitalSolver | None
    :param attitude: Optional attitude solver for split propagation.
    :type attitude: AttitudeSolver | None
    :param coupled: Optional coupled solver for joint orbit-attitude propagation.
    :type coupled: CoupledSolver | None
    :param tf: Final simulation time in seconds (required for split mode). With
        ``coupled`` the ``CoupledSolver``'s own ``tf`` is used.
    :type tf: float | None
    :param progress: Whether to display progress updates. With ``coupled`` the
        ``CoupledSolver``'s own ``progress`` is used.
    :type progress: bool
    :param progress_chunk_steps: Number of steps between progress updates. With
        ``coupled`` the ``CoupledSolver``'s own value is used.
    :type progress_chunk_steps: int
    :param ignore_thruster_force: Split mode only. Run thrusters of non-zero
        thrust on the split solver: their torque acts on the attitude, their
        net force is not applied to the two-body orbit, and ``simulate()``
        emits a ``ThrusterForceIgnoredWarning``. When ``False`` (default) such
        thrusters raise ``ValueError``.
    :type ignore_thruster_force: bool

    """
    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)
    orbital: OrbitalSolver | None = None
    attitude: AttitudeSolver | None = None
    coupled: CoupledSolver | None = None
    tf: float | None = None
    progress: bool = True
    progress_chunk_steps: int = 500
    ignore_thruster_force: bool = False

    def __setattr__(self, name: str, value: object) -> None:
        if name == "dynamics":
            require_unused_dynamics(value)
            if value is None:
                value = DynamicsConfig()
        object.__setattr__(self, name, value)

    def __post_init__(self) -> None:
        if not isinstance(self.ignore_thruster_force, bool):
            raise TypeError("ignore_thruster_force must be a bool")
        if (
            self.coupled is None and (self.orbital is None or self.attitude is None)
        ) or (
            self.coupled is not None
            and (self.orbital is not None or self.attitude is not None)
        ):
            raise ValueError(
                "provide a coupled solver or both orbital and attitude solvers"
            )
        if self.coupled is not None and self.ignore_thruster_force:
            raise ValueError(
                "ignore_thruster_force applies to the split solver only; "
                "a CoupledSolver applies the thruster force"
            )
        if self.coupled is None:
            if self.tf is None or not math.isfinite(float(self.tf)) or self.tf < 0:
                raise ValueError("separate solvers require a finite nonnegative tf")
            self.tf = float(self.tf)
            if (
                self.orbital is not None
                and self.attitude is not None
                and self.orbital.dt != self.attitude.dt
            ):
                raise ValueError("separate propagators require matching dt")
            if (
                isinstance(self.progress_chunk_steps, bool)
                or not isinstance(self.progress_chunk_steps, int)
                or self.progress_chunk_steps < 1
            ):
                raise ValueError("progress_chunk_steps must be a positive integer")
