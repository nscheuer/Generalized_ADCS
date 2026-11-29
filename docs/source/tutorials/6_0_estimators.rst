Estimators
==========

Estimators combine sensor readings with a dynamics model to infer the spacecraft state. Start with why raw measurements are not enough and with attitude determination, then build up Kalman filters and practical measurement limits.

* :doc:`6_1_filter_justification`
* :doc:`6_2_attitude_determination`
* :doc:`6_3_extended_kalman_filter`
* :doc:`6_4_ekf_with_bias_estimates`
* :doc:`6_5_ekf_with_residual_dipole_estimation`
* :doc:`6_6_ekf_with_disturbance_torque_estimation`
* :doc:`6_7_sensor_occlusion`
* :doc:`6_8_warm_start`

.. toctree::
   :maxdepth: 1
   :hidden:

   6_1_filter_justification
   6_2_attitude_determination
   6_3_extended_kalman_filter
   6_4_ekf_with_bias_estimates
   6_5_ekf_with_residual_dipole_estimation
   6_6_ekf_with_disturbance_torque_estimation
   6_7_sensor_occlusion
   6_8_warm_start
