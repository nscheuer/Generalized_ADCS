# Matrix Exponential & Van Loan Discretization (`helpers.math.matrix_exponential`)

Native matrix exponential and two Van Loan integrals. The attitude filters discretize their acceleration noise with `van_loan_discretize`; `zero_order_hold_noise` is a helper for an input held over a step with frozen dynamics (the filters take held command noise through the exact derivative of their RK4 step instead). Each backend implements the same algorithm in its own language, so the native simulation loops never call Python. The Python functions are exported from `GenADCS.backends.python.helpers.math`; the C++ and Rust versions are native internals without Python bindings.

## Mathematical Model

`matrix_exponential` uses scaling and squaring with the degree-13 diagonal Padé approximant (Higham 2005): with $s = \max(0, \lceil \log_2(\lVert A\rVert_1/\theta_{13})\rceil)$ and $\theta_{13} = 5.37$, it evaluates $r_{13}(A/2^s) = (V - U)^{-1}(V + U)$ and squares the result $s$ times.

`van_loan_discretize` discretizes $\dot{\mathbf{x}} = \mathbf{F}\mathbf{x} + \mathbf{w}$, $E[\mathbf{w}\mathbf{w}^T] = \mathbf{Q}_c\,\delta(t-s)$, over $\Delta t$ (Van Loan 1978):

$$
\exp\!\left(\begin{bmatrix} -\mathbf{F} & \mathbf{Q}_c \\ \mathbf{0} & \mathbf{F}^T \end{bmatrix}\Delta t\right) = \begin{bmatrix} \cdot & \mathbf{E}_{12} \\ \mathbf{0} & \mathbf{E}_{22} \end{bmatrix}, \qquad \boldsymbol{\Phi} = \mathbf{E}_{22}^T, \qquad \mathbf{Q}_d = \boldsymbol{\Phi}\,\mathbf{E}_{12} = \int_0^{\Delta t} e^{\mathbf{F}s}\mathbf{Q}_c e^{\mathbf{F}^Ts}\,ds.
$$

`zero_order_hold_noise` gives the covariance of an input error $\mathbf{w}_u \sim N(\mathbf{0}, \mathbf{Q}_u)$ held over the step, $\boldsymbol{\Gamma}\mathbf{Q}_u\boldsymbol{\Gamma}^T$ with $\boldsymbol{\Gamma} = \int_0^{\Delta t} e^{\mathbf{F}s}\mathbf{B}\,ds$, the top-right block of $\exp([[\mathbf{F}, \mathbf{B}], [\mathbf{0}, \mathbf{0}]]\Delta t)$. Both block layouts match v0.2.2's `van_loan_discretize` and `discretize_control_noise`.

References: C. F. Van Loan, "Computing Integrals Involving the Matrix Exponential," *IEEE Transactions on Automatic Control* 23(3):395–404, 1978; N. J. Higham, "The Scaling and Squaring Method for the Matrix Exponential Revisited," *SIAM Journal on Matrix Analysis and Applications* 26(4):1179–1193, 2005.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.helpers.math.matrix_exponential
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::math

.. cpp:function:: Eigen::MatrixXd matrix_exponential(const Eigen::MatrixXd &matrix)

   Scaling-and-squaring Padé(13) matrix exponential.

.. cpp:function:: std::pair<Eigen::MatrixXd, Eigen::MatrixXd> van_loan_discretize(const Eigen::MatrixXd &transfer, const Eigen::MatrixXd &continuous_psd, double dt)

   Return the transition matrix and discrete process noise.

.. cpp:function:: Eigen::MatrixXd zero_order_hold_noise(const Eigen::MatrixXd &transfer, const Eigen::MatrixXd &input, const Eigen::MatrixXd &input_covariance, double dt)

   Return the covariance of an input error held over the step.
```

These are native functions in `helpers/math/matrix_exponential.hpp`, used inside the C++
simulation loops. They have no Python binding.

:::

:::{tab-item} Rust
:sync: rust

Native functions in `math_native::matrix_exponential` on row-major slices:
`matrix_exponential(matrix, n)`, `van_loan_discretize(transfer, continuous_psd, n, dt)` and
`zero_order_hold_noise(transfer, input, input_covariance, n, m, dt)`. They are used inside the
Rust simulation loops and are not exposed to Python.

:::

::::
