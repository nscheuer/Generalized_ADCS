// Van Loan discretization uses continuous noise intensity and dt in seconds.
// See docs/source/CONVENTIONS.md.

#pragma once
#include <Eigen/Dense>
#include <utility>

namespace omni::math {
/// Return exp(A) by scaling and squaring with the degree-13 Pade approximant
/// (Higham 2005, "The Scaling and Squaring Method for the Matrix Exponential
/// Revisited", SIAM J. Matrix Anal. Appl. 26(4), doi:10.1137/04061101X).
Eigen::MatrixXd matrix_exponential(const Eigen::MatrixXd &matrix);

/// Discretize xdot = F x + w, E[w w^T] = Qc delta, over dt (Van Loan 1978,
/// IEEE Trans. Automatic Control 23(3), doi:10.1109/TAC.1978.1101743).
/// Returns (Phi, Qd) from exp([[-F, Qc], [0, F^T]] dt).
std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
van_loan_discretize(const Eigen::MatrixXd &transfer,
                    const Eigen::MatrixXd &continuous_psd, double dt);

/// Covariance Gamma Qu Gamma^T of an input error held over dt, where Gamma is
/// the top-right block of exp([[F, B], [0, 0]] dt) (Van Loan 1978).
Eigen::MatrixXd zero_order_hold_noise(const Eigen::MatrixXd &transfer,
                                      const Eigen::MatrixXd &input,
                                      const Eigen::MatrixXd &input_covariance,
                                      double dt);
} // namespace omni::math
