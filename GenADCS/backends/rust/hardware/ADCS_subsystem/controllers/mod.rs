pub mod allocator;
pub mod attitude_controller;
pub mod bcross;
pub mod bdot;
pub mod controller;
pub mod controllers_py;
pub mod desaturation;
pub mod feedback;
pub mod feedforward;
pub mod lovera;
pub mod magspin;
pub mod runtime;
pub mod wisniewski;
pub mod wisniewski_pd;

pub use allocator::{
    allocate_l2, allocate_linfinity, allocate_lp, allocate_qp, saturate_wheels, Allocator,
    L2Allocator, LInfinityAllocator, LPAllocator, QPAllocator, ALLOC_L2, ALLOC_LINFINITY,
    ALLOC_LP, ALLOC_QP,
};
pub use attitude_controller::AttitudeController;
pub use bcross::BCross;
pub use bdot::BDot;
pub use controller::{
    allocate_dipoles, magnetic_attitude_error, read_first_sensor_body, Controller, NoController,
    SensorConfig, CTRL_ATTITUDE, CTRL_BCROSS, CTRL_BDOT, CTRL_LOVERA, CTRL_MAGSPIN, CTRL_NONE,
    CTRL_WISNIEWSKI, CTRL_WISNIEWSKI_PD,
};
pub use desaturation::{
    hogan_schaub_mtq_dump, hogan_schaub_u0, DesatTarget, Desaturation, HoganSchaubManagement,
    NoDesaturation, DESAT_HOGAN_SCHAUB, DESAT_NONE,
};
pub use feedback::{
    mrp_feedback_linearized_step, quaternion_pd_step, to_gain_matrix, Feedback, GainInput,
    MRPFeedbackLinearized, Mat3, QuaternionPD, FB_MRP_FEEDBACK_LINEARIZED, FB_QUATERNION_PD,
};
pub use feedforward::{passthrough_step, Feedforward, Passthrough, FF_PASSTHROUGH};
pub use lovera::Lovera;
pub use magspin::MagSpin;
pub use runtime::{
    init_controller_work, prepare_controllers, step_controller, sync_actuator_enable,
    validate_desaturation_targets, ControllerRuntime, ControllerTable, CTRL_PARAM_WIDTH,
};
pub use wisniewski::Wisniewski;
pub use wisniewski_pd::WisniewskiPD;

#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/test_allocation_geometry.rs"]
mod test_allocation_geometry;
#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/test_bdot.rs"]
mod test_bdot;
#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/test_bcross.rs"]
mod test_bcross;
#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/test_attitudecontroller.rs"]
mod test_attitudecontroller;
#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/test_lovera.rs"]
mod test_lovera;
#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/test_wisniewski.rs"]
mod test_wisniewski;
#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/test_magspin.rs"]
mod test_magspin;
#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/feedforward/test_passthrough.rs"]
mod test_passthrough;
#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/feedback/test_mrpfeedbacklinearization.rs"]
mod test_mrpfeedbacklinearization;
#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/feedback/test_quaternionpd.rs"]
mod test_quaternionpd;
#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/desaturation/test_hoganschaubdesaturation.rs"]
mod test_hoganschaubdesaturation;
#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/allocators/test_l2allocator.rs"]
mod test_l2allocator;
#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/allocators/test_linftyallocator.rs"]
mod test_linftyallocator;
#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/allocators/test_lpallocator.rs"]
mod test_lpallocator;
#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/allocators/test_qpallocator.rs"]
mod test_qpallocator;
#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/allocators/test_allocator_sizes.rs"]
mod test_allocator_sizes;

#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/controllers/test_wisniewski_pd.rs"]
mod test_wisniewski_pd;
