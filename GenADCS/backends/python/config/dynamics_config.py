from dataclasses import dataclass, field


@dataclass(slots=True)
class DynamicsConfig:
    r"""Configured force and torque model instances for a simulation.

    :param forces: List of force model instances.
    :type forces: list[object]
    :param torques: List of torque model instances.
    :type torques: list[object]

    """

    forces: list[object] = field(default_factory=list[object])
    torques: list[object] = field(default_factory=list[object])
