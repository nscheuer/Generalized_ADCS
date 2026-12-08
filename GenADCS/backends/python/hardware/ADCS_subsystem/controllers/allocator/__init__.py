"""Torque allocation components for AttitudeController."""

from .allocator import (
    ALLOC_L2,
    ALLOC_LINFINITY,
    ALLOC_LP,
    ALLOC_QP,
    ALLOC_QPG,
    ALLOC_QPW,
    Allocator,
    desaturate_nullspace,
)
from .l2allocator import L2Allocator, allocate_l2
from .linftyallocator import LInfinityAllocator, allocate_linfinity
from .lpallocator import LPAllocator, allocate_lp
from .qpallocator import QPAllocator, allocate_qp
from .qpgallocator import QPGAllocator, allocate_qpg
from .qpwallocator import QPWAllocator, allocate_qpw

__all__ = [
    "Allocator",
    "L2Allocator",
    "LInfinityAllocator",
    "LPAllocator",
    "QPAllocator",
    "QPWAllocator",
    "QPGAllocator",
    "ALLOC_L2",
    "ALLOC_LINFINITY",
    "ALLOC_LP",
    "ALLOC_QP",
    "ALLOC_QPW",
    "ALLOC_QPG",
    "allocate_l2",
    "allocate_linfinity",
    "allocate_lp",
    "allocate_qp",
    "allocate_qpw",
    "allocate_qpg",
    "desaturate_nullspace",
]
