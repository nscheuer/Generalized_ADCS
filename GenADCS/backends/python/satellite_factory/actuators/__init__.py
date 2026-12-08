"""Magnetorquer and reaction-wheel presets (GenADCS 0.2.2 ``satellite_factory.actuators``)."""

from .magnetorquers import (
    create_estcube1_magnetorquers,
    create_gnb_air_core_magnetorquers,
    create_isis_magnetorquer_board,
    create_moveii_pcb_magnetorquers,
    create_stras_space_torque_rods,
)
from .reaction_wheels import (
    create_cubewheel_smallplus_rw,
    create_sfl_reaction_wheels,
    create_sinclair_interplanetary_momentum_wheel,
)

__all__ = [
    "create_estcube1_magnetorquers",
    "create_gnb_air_core_magnetorquers",
    "create_isis_magnetorquer_board",
    "create_cubewheel_smallplus_rw",
    "create_moveii_pcb_magnetorquers",
    "create_sfl_reaction_wheels",
    "create_sinclair_interplanetary_momentum_wheel",
    "create_stras_space_torque_rods",
]
