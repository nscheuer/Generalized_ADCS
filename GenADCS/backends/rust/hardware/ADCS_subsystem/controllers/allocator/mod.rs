// The module path mirrors the Python package layout.
#[allow(clippy::module_inception)]
pub mod allocator;
pub mod l2allocator;
pub mod linftyallocator;
pub mod lpallocator;
pub mod qpallocator;

pub use allocator::{
    check_combined_sizes, check_nullspace_sizes, desaturate_nullspace, saturate_wheels, Allocator,
    ALLOC_L2, ALLOC_LINFINITY, ALLOC_LP, ALLOC_QP,
};
pub use l2allocator::{allocate_l2, check_l2_sizes, L2Allocator};
pub use linftyallocator::{allocate_linfinity, check_linfinity_sizes, LInfinityAllocator};
pub use lpallocator::{allocate_lp, LPAllocator};
pub use qpallocator::{allocate_qp, QPAllocator};
