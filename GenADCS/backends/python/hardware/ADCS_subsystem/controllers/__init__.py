"""ADCS control laws."""

from .allocator import (
    Allocator,
    L2Allocator,
    LInfinityAllocator,
    LPAllocator,
    QPAllocator,
    QPGAllocator,
    QPWAllocator,
)
from .attitude_controller import AttitudeController
from .bcross import BCross
from .bdot import BDot
from .controller import Controller, NoController
from .desaturation import Desaturation, HoganSchaubManagement, NoDesaturation
from .feedback import Feedback, MRPFeedbackLinearized, QuaternionPD
from .feedforward import Feedforward, Passthrough
from .lovera import Lovera
from .magspin import MagSpin
from .wisniewski import Wisniewski

__all__ = [
    "Controller",
    "NoController",
    "BDot",
    "BCross",
    "Lovera",
    "MagSpin",
    "Wisniewski",
    "AttitudeController",
    "Feedforward",
    "Passthrough",
    "Feedback",
    "MRPFeedbackLinearized",
    "QuaternionPD",
    "Allocator",
    "L2Allocator",
    "LInfinityAllocator",
    "LPAllocator",
    "QPAllocator",
    "QPWAllocator",
    "QPGAllocator",
    "Desaturation",
    "NoDesaturation",
    "HoganSchaubManagement",
]
