# Attitude Estimator

Attitude estimators fuse gyroscope, magnetometer, sun sensor, star tracker, and Earth sensor measurements to estimate spacecraft attitude $\hat{\mathbf{q}}$ and gyroscope bias $\hat{\mathbf{b}}_g$ (and optionally direction-correction states):

$$\dot{\hat{\mathbf{q}}} = \frac{1}{2} \hat{\mathbf{q}} \otimes \begin{bmatrix} 0 \\ \tilde{\boldsymbol{\omega}} - \hat{\mathbf{b}}_g \end{bmatrix}, \qquad \mathbf{P}_{k|k} = (\mathbf{I} - \mathbf{K}_k \mathbf{H}_k)\mathbf{P}_{k|k-1}.$$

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

   Multiplicative Extended Kalman Filter for attitude and gyro bias estimation.

.. cpp:class:: AttitudeBatchedUKF

   Batched Unscented Kalman Filter for attitude estimation.

.. cpp:class:: AttitudeSequentialUKF

   Sequential Unscented Kalman Filter for attitude estimation.

.. cpp:class:: AttitudeSequentialSRUKF

   Sequential Square-Root Unscented Kalman Filter for attitude estimation.

.. cpp:class:: AugmentedAttitudeMEKF

   Augmented MEKF with direction-correction states.

.. cpp:class:: AugmentedAttitudeUKF

   Augmented UKF with direction-correction states.

.. cpp:class:: AugmentedAttitudeSRUKF

   Augmented Square-Root UKF with direction-correction states.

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

   Multiplicative Extended Kalman Filter for attitude and gyro bias estimation.

.. describe:: struct AttitudeBatchedUKF

   Batched Unscented Kalman Filter for attitude estimation.

.. describe:: struct AttitudeSequentialUKF

   Sequential Unscented Kalman Filter for attitude estimation.

.. describe:: struct AttitudeSequentialSRUKF

   Sequential Square-Root Unscented Kalman Filter for attitude estimation.

.. describe:: struct AugmentedAttitudeMEKF

   Augmented MEKF with direction-correction states.

.. describe:: struct AugmentedAttitudeUKF

   Augmented UKF with direction-correction states.

.. describe:: struct AugmentedAttitudeSRUKF

   Augmented Square-Root UKF with direction-correction states.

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
