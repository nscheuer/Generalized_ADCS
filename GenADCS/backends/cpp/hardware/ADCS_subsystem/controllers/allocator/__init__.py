"""C++ backend reaction-wheel torque allocators."""

from ..._adcs_subsystem import (
    Allocator,
    L2Allocator,
    LInfinityAllocator,
    LPAllocator,
    QPAllocator,
    QPGAllocator,
    QPWAllocator,
    allocate_l2,
    allocate_linfinity,
    allocate_lp,
    allocate_qp,
    allocate_qpg,
    allocate_qpw,
)

__all__ = [
    "Allocator",
    "L2Allocator",
    "LInfinityAllocator",
    "LPAllocator",
    "QPAllocator",
    "QPWAllocator",
    "QPGAllocator",
    "allocate_l2",
    "allocate_linfinity",
    "allocate_lp",
    "allocate_qp",
    "allocate_qpw",
    "allocate_qpg",
]
