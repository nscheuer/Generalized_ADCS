Attitude Determination and Estimation
=====================================

Estimators combine sensor readings with a dynamics model to infer the spacecraft state. This unit starts from why raw measurements are not enough, determines attitude from two vector measurements, then builds up a multiplicative extended Kalman filter step by step.

The numbers quoted on these pages come from the Python backend with seed 17.
The Rust backend reproduces them. The C backend currently gives different,
in places much worse, results: on the :doc:`warm_start` page its cold start
does not converge.

After this unit you should be able to:

- Explain why raw sensor readings do not directly give the attitude.
- Determine attitude from two vector measurements with TRIAD.
- Describe how a multiplicative extended Kalman filter (MEKF) propagates its estimate between measurements and corrects it as readings arrive.
- Augment the filter state to estimate gyro bias, a residual magnetic dipole, or an unmodeled disturbance torque.
- Explain how the filter keeps estimating through eclipse, and how a QUEST warm start gives the filter a better initial attitude.

.. toctree::
   :maxdepth: 1

   why_filter
   attitude_determination
   extended_kalman_filter
   ekf_bias_estimation
   ekf_residual_dipole_estimation
   ekf_disturbance_torque_estimation
   sensor_occlusion
   warm_start
