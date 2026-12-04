"""Torque allocation components for AttitudeController."""

from .allocator import (
    ALLOC_L2,
    ALLOC_LINFINITY,
    ALLOC_LP,
    ALLOC_QP,
    Allocator,
    desaturate_nullspace,
)
from .l2allocator import L2Allocator, allocate_l2
from .linftyallocator import LInfinityAllocator, allocate_linfinity
from .lpallocator import LPAllocator, allocate_lp
from .qpallocator import QPAllocator, allocate_qp

__all__ = [
    "Allocator",
    "L2Allocator",
    "LInfinityAllocator",
    "LPAllocator",
    "QPAllocator",
    "ALLOC_L2",
    "ALLOC_LINFINITY",
    "ALLOC_LP",
    "ALLOC_QP",
    "allocate_l2",
    "allocate_linfinity",
    "allocate_lp",
    "allocate_qp",
    "desaturate_nullspace",
]
