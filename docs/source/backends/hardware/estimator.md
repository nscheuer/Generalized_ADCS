# Attitude Estimator

Attitude estimators fuse gyroscope, magnetometer, Sun sensor, star tracker, and Earth sensor measurements to estimate the attitude quaternion $\hat{\mathbf{q}}$ (scalar first, Hamilton product, mapping inertial vectors into the body frame) and the body rate $\hat{\boldsymbol{\omega}}$. The kinematics are

$$\dot{\mathbf{q}} = -\frac{1}{2} \begin{bmatrix} 0 \\ \boldsymbol{\omega} \end{bmatrix} \otimes \mathbf{q}.$$

The rate is a filter state and the gyroscope is a measurement of it, like any other sensor; there is no gyro-driven propagation. Between sensor samples the filters assume a constant body rate with white angular acceleration of spectral density `acceleration_psd`, so the nominal state propagates as $\hat{\mathbf{q}}_{k+1} = \operatorname{Exp}(-\hat{\boldsymbol{\omega}}\,\Delta t) \otimes \hat{\mathbf{q}}_k$. The augmented filters switch to RK4 integration of Euler's equations (with the known inertia, applied actuator torque and wheel momentum) when an inertia, residual-dipole or external-torque block is enabled.

- `AttitudeEKF` estimates the quaternion directly, with a 7×7 covariance over `[q, ω]`.
- `AttitudeMEKF` keeps a 6×6 covariance over a left (body-frame) attitude error $\delta\boldsymbol{\theta}$ and the rate error. Each update uses the Joseph form $\mathbf{P}^+ = (\mathbf{I} - \mathbf{K}\mathbf{H})\mathbf{P}(\mathbf{I} - \mathbf{K}\mathbf{H})^T + \mathbf{K}\mathbf{R}\mathbf{K}^T$, folds the error into the quaternion, $\hat{\mathbf{q}} \leftarrow \operatorname{Exp}(\delta\boldsymbol{\theta}) \otimes \hat{\mathbf{q}}$, and resets the covariance with $\boldsymbol{\Gamma} = \mathbf{I} + \frac{1}{2}[\delta\boldsymbol{\theta}\times]$ on the attitude block. The equations are in the {doc}`Extended Kalman Filter lesson <../../learning_adcs/extended_kalman_filter>`.
- `AugmentedAttitudeMEKF`, `AugmentedAttitudeUKF` and `AugmentedAttitudeSRUKF` append optional blocks to that state, in this order: sensor biases (for each sensor with `estimate_bias=True`), the six inertia parameters, a body-frame residual magnetic dipole, and a body-frame external torque. Each block is a random walk with its own spectral density.

## Unscented filters

`AttitudeSequentialUKF`, `AttitudeBatchedUKF`, `AttitudeSequentialSRUKF` and the augmented UKFs use the same left-multiplicative rotation-vector error and the same reset $\boldsymbol{\Gamma}$ as the MEKF. For an $n$-dimensional error state they draw $2n + 1$ sigma points $\hat{\mathbf{x}} \pm \gamma\,\mathbf{S}_i$ from the Cholesky factor $\mathbf{S}$ of $\mathbf{P}$, with

$$\lambda = \alpha^2 (n + \kappa) - n, \quad \gamma = \sqrt{n + \lambda}, \quad w^m_0 = \frac{\lambda}{n + \lambda}, \quad w^c_0 = w^m_0 + 1 - \alpha^2 + \beta, \quad w^m_i = w^c_i = \frac{1}{2(n + \lambda)}.$$

The defaults $\alpha = 1$, $\beta = 2$, $\kappa = 0$ give $\lambda = 0$, $w^m_0 = 0$, $w^c_0 = 2$ and, for the 6-state filters, $\gamma = \sqrt{6}$. The attitude part of each sigma point is applied as $\operatorname{Exp}(\gamma\,\mathbf{S}_i) \otimes \hat{\mathbf{q}}$; if the widest point would rotate more than $2\arcsin 0.95$ (about 144°), the six-state UKFs shrink $\alpha$ for that step so that every point stays on the chart, and the augmented UKFs clip that point's attitude offset. `alpha`, `beta` and `kappa` are constructor arguments.

- The **sequential** UKF processes one sensor at a time and regenerates the sigma points from the updated covariance before each sensor. The result depends slightly on the sensor order, and the cost grows with the number of sensors.
- The **batched** UKF stacks every valid reading of a sample into one measurement vector and one update, so it does not depend on order, at the cost of a larger innovation covariance.
- The **square-root** UKF is sequential, but propagates and updates the Cholesky factor directly (QR decompositions and rank-1 updates), which keeps the covariance positive definite in poorly conditioned cases.

All filters skip readings that are unavailable: a NaN reading (for example a Sun sensor in eclipse or a direction outside a fine sensor's field of view) or a reading from a disabled sensor.

## Singular innovation covariance

Every filter and backend uses one test before it solves with an innovation covariance $\mathbf{S}$. $\mathbf{S}$ is first scaled to a unit diagonal, $\hat{\mathbf{S}} = \mathbf{D}\mathbf{S}\mathbf{D}$ with $\mathbf{D} = \operatorname{diag}(\mathbf{S})^{-1/2}$, so the test does not depend on the units of the readings. $\mathbf{S}$ counts as singular when it is not finite, has a non-positive diagonal entry, or has a Cholesky pivot of $\hat{\mathbf{S}}$ at or below $10^{-12}$ (about 4500 machine epsilons). A sequential filter then skips that reading, and every backend prints a warning that ends in `update skipped (innovation covariance is singular)`. The batched UKF keeps the sensor blocks in sensor order while the kept rows pass the test, and drops only the blocks that fail, with the warning `batched UKF sensor <index> update skipped (innovation covariance is singular)`. The square-root filters apply the same test to their factor: $S_{z,ii}^2 / \sum_j S_{z,ij}^2$ is the same scaled pivot.

A magnetometer cannot see a rotation about the field it measures. Its Jacobian therefore has a left null vector $\mathbf{u}$ along the predicted field, $\mathbf{H}^T\mathbf{u} = 0$, and $\mathbf{u}^T\mathbf{S}\mathbf{u} = \mathbf{u}^T\mathbf{R}\mathbf{u}$. With a very precise magnetometer $\mathbf{S}$ is numerically singular along $\mathbf{u}$, even though the reading fully determines the two other axes. When $\mathbf{R}$ is isotropic, the gain does not depend on the variance along $\mathbf{u}$ (this is the QUEST measurement model of Shuster and Oh, whose covariance is singular along the measured direction). For every three-component reading, `AttitudeEKF`, `AttitudeMEKF` and `AugmentedAttitudeMEKF` therefore take $\mathbf{u}$ as the normalized largest cross product of two columns of $\mathbf{H}$. When $\lVert\mathbf{H}^T\mathbf{u}\rVert \le 10^{-6}\lVert\mathbf{H}\rVert_F$, they add $\tfrac{1}{2}\operatorname{tr}(\mathbf{H}\mathbf{P}\mathbf{H}^T)\,\mathbf{u}\mathbf{u}^T$ to the $\mathbf{S}$ used for the gain. The covariance update keeps the true $\mathbf{R}$, and the recorded innovation covariance and NIS use the true $\mathbf{S}$ (NIS is NaN when that $\mathbf{S}$ fails the test). A magnetometer whose bias is estimated has no null direction, because the bias columns make $\mathbf{H}$ full rank, so nothing is added. The unscented filters do not need the term: their $\mathbf{P}_{zz}$ along the field holds the second-order spread of the sigma points, and with a magnetometer variance of $10^{-30}$ T² none of them met the singular test in a 90° cold start.

References: E. A. Wan and R. van der Merwe, "The Unscented Kalman Filter for Nonlinear Estimation," *Proc. IEEE AS-SPCC Symposium*, 2000; R. van der Merwe and E. A. Wan, "The Square-Root Unscented Kalman Filter for State and Parameter-Estimation," *Proc. ICASSP*, 2001; J. L. Crassidis and F. L. Markley, "Unscented Filtering for Spacecraft Attitude Estimation," *J. Guidance, Control, and Dynamics* 26(4):536–542, 2003.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.base
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_ekf
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_mekf
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_batched_ukf
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_sequential_ukf
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_sequential_srukf
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.augmented_attitude_mekf
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.augmented_attitude_ukf
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.augmented_attitude_srukf
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::estimator

.. cpp:class:: AttitudeEKF

   Extended Kalman Filter for attitude estimation.

.. cpp:class:: AttitudeMEKF

   Multiplicative Extended Kalman Filter for attitude and rate estimation.

.. cpp:class:: AttitudeBatchedUKF

   Batched Unscented Kalman Filter for attitude estimation.

.. cpp:class:: AttitudeSequentialUKF

   Sequential Unscented Kalman Filter for attitude estimation.
   With ``fine_sensor_underweighting`` on (default off), a fine Sun or Earth
   sensor update adds to its noise covariance ``R`` the covariance of the
   angle curvature that the sigma points cannot see, computed from the prior
   (the cross terms of ``(1/2) tr(H_a P H_b P)``). It scales with the fourth
   power of the prior width and has no tuning parameter. It never reaches
   exactly zero: with a 1 mrad sensor it is below 1% of ``R`` for a prior
   under about 0.01 rad.

.. cpp:class:: AttitudeSequentialSRUKF

   Sequential Square-Root Unscented Kalman Filter for attitude estimation.
   With ``fine_sensor_underweighting`` on (default off), a fine Sun or Earth
   sensor update adds to its noise covariance ``R`` the covariance of the
   angle curvature that the sigma points cannot see, computed from the prior
   (the cross terms of ``(1/2) tr(H_a P H_b P)``). It scales with the fourth
   power of the prior width and has no tuning parameter. It never reaches
   exactly zero: with a 1 mrad sensor it is below 1% of ``R`` for a prior
   under about 0.01 rad.

.. cpp:class:: AugmentedAttitudeMEKF

   Augmented MEKF with optional sensor bias, inertia, residual dipole and external torque states.

.. cpp:class:: AugmentedAttitudeUKF

   Augmented UKF with optional sensor bias, inertia, residual dipole and external torque states.

.. cpp:class:: AugmentedAttitudeSRUKF

   Augmented square-root UKF with optional sensor bias, inertia, residual dipole and external torque states.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct AttitudeEKF

   Extended Kalman Filter for attitude estimation.

.. describe:: struct AttitudeMEKF

   Multiplicative Extended Kalman Filter for attitude and rate estimation.

.. describe:: struct AttitudeBatchedUKF

   Batched Unscented Kalman Filter for attitude estimation.

.. describe:: struct AttitudeSequentialUKF

   Sequential Unscented Kalman Filter for attitude estimation.
   With ``fine_sensor_underweighting`` on (default off), a fine Sun or Earth
   sensor update adds to its noise covariance ``R`` the covariance of the
   angle curvature that the sigma points cannot see, computed from the prior
   (the cross terms of ``(1/2) tr(H_a P H_b P)``). It scales with the fourth
   power of the prior width and has no tuning parameter. It never reaches
   exactly zero: with a 1 mrad sensor it is below 1% of ``R`` for a prior
   under about 0.01 rad.

.. describe:: struct AttitudeSequentialSRUKF

   Sequential Square-Root Unscented Kalman Filter for attitude estimation.
   With ``fine_sensor_underweighting`` on (default off), a fine Sun or Earth
   sensor update adds to its noise covariance ``R`` the covariance of the
   angle curvature that the sigma points cannot see, computed from the prior
   (the cross terms of ``(1/2) tr(H_a P H_b P)``). It scales with the fourth
   power of the prior width and has no tuning parameter. It never reaches
   exactly zero: with a 1 mrad sensor it is below 1% of ``R`` for a prior
   under about 0.01 rad.

.. describe:: struct AugmentedAttitudeMEKF

   Augmented MEKF with optional sensor bias, inertia, residual dipole and external torque states.

.. describe:: struct AugmentedAttitudeUKF

   Augmented UKF with optional sensor bias, inertia, residual dipole and external torque states.

.. describe:: struct AugmentedAttitudeSRUKF

   Augmented square-root UKF with optional sensor bias, inertia, residual dipole and external torque states.
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Attitude Batched UKF <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_batched_ukf>
Attitude EKF <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_ekf>
Attitude Mekf <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_mekf>
Attitude Sequential SRUKF <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_srukf>
Attitude Sequential UKF <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_ukf>
Augmented Attitude Mekf <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_mekf>
Augmented Attitude SRUKF <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_srukf>
Augmented Attitude UKF <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_ukf>
Base <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/base>
Direction Updates <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/direction_updates>
Runtime <../python_reference/hardware/ADCS_subsystem/estimator/runtime>
```

<!-- Python module pages: generated end -->
