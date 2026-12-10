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

.. cpp:function:: CensoredMoments censored_gaussian_moments(double mean, double variance, double lower, double upper)

   Moments of a clipped Gaussian.

.. cpp:function:: CensoredTerms censored_measurement_terms(double mean, double variance, double noise_variance, double lower, double floor, double ceiling)

   Predicted reading, slope and noise variance for a clipped scalar measurement.

.. cpp:function:: CensoredTerms censored_measurement_update(double reading, double mean, double variance, double noise_variance, double lower, double floor, double ceiling, double least, double greatest)

   The same terms for one reading, with the step of the prediction bounded.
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

.. describe:: fn censored_gaussian_moments(mean, variance, lower, upper) -> CensoredMoments

   Moments of a clipped Gaussian.

.. describe:: fn censored_measurement_terms(mean, variance, noise_variance, lower, floor, ceiling) -> CensoredTerms

   Predicted reading, slope and noise variance for a clipped scalar measurement.

.. describe:: fn censored_measurement_update(reading, mean, variance, noise_variance, lower, floor, ceiling, least, greatest) -> CensoredTerms

   The same terms for one reading, with the step of the prediction bounded.
```

:::

::::

## Clipped coarse Sun sensor readings

A coarse Sun sensor reads

$$y = \operatorname{clip}\big(k \max(0, \mathbf{n}\cdot\hat{\mathbf{s}}) + b + v,\; 0,\; y_\text{sat}\big), \qquad v \sim \mathcal{N}(0, \sigma_v^2).$$

A reading at a limit is not a point on the cosine law: it says only that the Sun is at or beyond that limit. `AttitudeEKF`, `AttitudeMEKF`, `AttitudeSequentialUKF`, `AttitudeSequentialSRUKF` and `AttitudeBatchedUKF` therefore update on the moments of the clipped reading, in the manner of the Tobit Kalman filter. With $u = k\,\mathbf{n}\cdot\hat{\mathbf{s}} + b$ the unclipped prediction, of mean $\bar u$ and variance $S_u$ under the state uncertainty, `censored_measurement_terms` returns

- the predicted reading $\mathrm{E}[y]$;
- the slope $\lambda = \mathrm{Cov}(u, y) / S_u$, the probability that the reading follows $u$. The filters scale the measurement Jacobian, or the sigma-point deviations of $u$, by $\lambda$;
- the noise variance $\mathrm{Var}[y] - \lambda^2 S_u$ that replaces $\sigma_v^2$.

The gain is then $\mathbf{K} = \lambda\,\mathbf{P}_{xu} / \mathrm{Var}[y]$ and the covariance update removes $\mathbf{K}\,\mathrm{Var}[y]\,\mathbf{K}^\mathsf{T}$.

What this means in use:

- **Far from both limits nothing changes.** When $\bar u$ is more than 8.5 standard deviations (state and noise together) inside $(\max(b, 0),\, y_\text{sat})$ the result is exactly $(\bar u, 1, \sigma_v^2)$, and the update is the same arithmetic as without this step.
- **Near the day/night edge or saturation** the gain fades with the probability that the sensor is unclipped. A reading of zero pulls the estimate towards the dark side instead of onto the cosine law. A valid reading still corrects an estimate that had the sensor in the dark or in saturation, where the EKF and MEKF Jacobian used to be zero.
- **In the dark** the predicted reading is the dark reading $\max(0, b + v)$ and the gain is zero.

These terms give the best *linear* update over all readings, under a Gaussian $u$. Two bounds, applied by `censored_measurement_update`, keep one reading from moving the estimate further than it can justify:

- **An unclipped reading is not overshot.** A reading below saturation and more than 5 $\sigma_v$ above the dark level is $u + v$. The step of $\bar u$ is then no longer than the plain Kalman step $S_u / (S_u + \sigma_v^2)\,(y - \bar u)$: the noise variance is raised until it is. Without this, an estimate 1 standard deviation in the dark moves almost twice too far on a clearly lit reading.
- **A wide prior stays stable.** $u$ lies within $b \pm k$, so the terms are computed with $S_u$ capped at $k^2/3$, the variance of the cosine for an attitude that is not known at all. With a prior near 1 rad the linearised $S_u$ exceeds that, a clipped reading would look uninformative, and the MEKF covariance would grow without limit.

The cap is inactive for a prior below 0.57 rad.

The sensor model, eclipse handling, the other sensors and the augmented estimators are unchanged. The augmented estimators still linearise (or pass sigma points through) the clipped cosine law. `censored_measurement_terms` and `censored_measurement_update` take their limits as arguments, so other saturating channels can use them; only the coarse Sun sensor does.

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
Censored Measurement <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/censored_measurement>
Direction Updates <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/direction_updates>
Runtime <../python_reference/hardware/ADCS_subsystem/estimator/runtime>
```

<!-- Python module pages: generated end -->
