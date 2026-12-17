// The module path mirrors the Python package layout.
#[allow(clippy::module_inception)]
pub mod feedback;
pub mod mrpfeedbacklinearization;
pub mod quaternionpd;

pub(crate) use feedback::finite_gain_matrix;
pub use feedback::{
    to_gain_matrix, Feedback, GainInput, Mat3, FB_MRP_FEEDBACK_LINEARIZED, FB_QUATERNION_PD,
};
pub use mrpfeedbacklinearization::{mrp_feedback_linearized_step, MRPFeedbackLinearized};
pub use quaternionpd::{quaternion_pd_step, QuaternionPD};
