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

   Augmented MEKF with direction-correction states.

.. cpp:class:: AugmentedAttitudeUKF

   Augmented UKF with direction-correction states.

.. cpp:class:: AugmentedAttitudeSRUKF

   Augmented Square-Root UKF with direction-correction states.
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

   Augmented MEKF with direction-correction states.

.. describe:: struct AugmentedAttitudeUKF

   Augmented UKF with direction-correction states.

.. describe:: struct AugmentedAttitudeSRUKF

   Augmented Square-Root UKF with direction-correction states.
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
