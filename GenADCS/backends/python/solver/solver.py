import math
from dataclasses import dataclass, field

from GenADCS.backends.python.config.dynamics_config import DynamicsConfig

from .attitude_solver import AttitudeSolver
from .coupled_solver import CoupledSolver
from .orbital_solver import OrbitalSolver


@dataclass(slots=True)
class Solver:
    r"""Top-level simulation solver configuration.

    Supports either a coupled propagator or a split orbital + attitude
    propagator pair with matching time steps.

    :param dynamics: Not used for the force and torque models: ``simulate()``
        takes them from its own ``dynamics`` argument. ``simulate()`` raises
        ``ValueError`` when this holds a model that differs from that argument.
    :type dynamics: DynamicsConfig
    :param orbital: Optional orbital solver for split propagation.
    :type orbital: OrbitalSolver | None
    :param attitude: Optional attitude solver for split propagation.
    :type attitude: AttitudeSolver | None
    :param coupled: Optional coupled solver for joint orbit-attitude propagation.
    :type coupled: CoupledSolver | None
    :param tf: Final simulation time in seconds (required for split mode). With
        ``coupled`` the ``CoupledSolver``'s own ``tf``, ``progress`` and
        ``progress_chunk_steps`` are used. Giving a different value here raises
        ``ValueError``.
    :type tf: float | None
    :param progress: Whether to display progress updates.
    :type progress: bool
    :param progress_chunk_steps: Number of steps between progress updates.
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
        if self.coupled is not None:
            # A default cannot be told apart from a value the caller left out.
            for name, default in (("tf", None), ("progress", True), ("progress_chunk_steps", 500)):
                value, used = getattr(self, name), getattr(self.coupled, name)
                if value != default and value != used:
                    raise ValueError(
                        f"{name}={value!r} differs from the CoupledSolver's {used!r}, "
                        "which is the one used; set it on the CoupledSolver"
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
