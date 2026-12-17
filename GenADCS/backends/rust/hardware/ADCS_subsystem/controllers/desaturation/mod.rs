// The module path mirrors the Python package layout.
#[allow(clippy::module_inception)]
pub mod desaturation;
pub mod hoganschaubdesaturation;

pub use desaturation::{Desaturation, NoDesaturation, DESAT_HOGAN_SCHAUB, DESAT_NONE};
pub use hoganschaubdesaturation::{
    add_leftover_mtq_dump, hogan_schaub_mtq_dump, hogan_schaub_u0, DesatTarget,
    HoganSchaubManagement,
};
