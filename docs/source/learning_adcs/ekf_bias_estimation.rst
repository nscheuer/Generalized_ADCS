EKF with Bias Estimates
=======================

This example keeps the same satellite, sensor noise, and fixed gyro offsets
as the previous page, but the filter no longer knows the gyro bias. An
``AugmentedAttitudeMEKF`` adds the three gyro biases to the filter state, so
it estimates them while it estimates attitude and rate [#biasstate]_:

.. math::

   \mathbf x = \begin{bmatrix} \delta\boldsymbol\theta & \boldsymbol\omega & \mathbf b_g \end{bmatrix}^{T},
   \qquad
   \tilde{\boldsymbol\omega} = \boldsymbol\omega + \mathbf b_g + \text{noise}.

The bias estimate starts at zero with an uncertainty of 0.004 rad/s per axis,
and is updated from incoming measurements. A small ``sensor_bias_psd`` lets it
change slowly over time. Setting ``estimate_bias=True`` on the
``Gyroscope`` is what tells the augmented filter to estimate that sensor's
bias instead of subtracting the configured value.

To see what the bias does, the script flies the same filter twice with the
same noise. In the first run, the bias states have zero initial uncertainty
and zero process noise, so they stay frozen at zero: the filter ignores the
bias. In the second run, the filter estimates it.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_estimation/ekf_bias_estimation.py

      # save the figure
      python GenADCS/examples/learning_adcs/attitude_estimation/ekf_bias_estimation.py --save out

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_estimation/ekf_bias_estimation.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_estimation/ekf_bias_estimation.py
   :start-at: def fly(bias_sigma):
   :end-before: def angle_error_deg

After the first 600 s, the filter that ignores the bias has an average
attitude error of 4.4° (up to 7.2°): it keeps reading a rate that is about
0.15 °/s off and has to be pulled back by the Sun and field measurements at
every update. The filter that estimates the bias averages 1.6° (up to 3.5°),
as good as the filter on the previous page that was told the bias. Its bias
estimate is [2.23, −1.18, 1.45] mrad/s after 300 s and
[1.92, −1.31, 0.92] mrad/s after 1200 s; the true bias is
[2.0, −1.5, 1.0] mrad/s. The bias converges slowly because each component
shows up only through the small attitude drift it causes between updates.
The filter's own bias 1-sigma is about 0.23 mrad/s per axis at 300 s and
0.11 mrad/s at 1200 s, so the remaining 0.19 mrad/s error in y is within two
sigma.

The upper plot shows attitude angle error for both runs. The lower plot
compares each estimated gyro bias with the simulated bias. The true attitude
and bias are available here only because this is a simulation.

.. image:: ../_static/learning_adcs/attitude_estimation/ekf_bias_estimation.png
   :alt: Top, attitude error over 1200 s: the run that ignores the gyro bias stays between about 2 and 11 degrees, while the run that estimates it stays mostly below 3 degrees. Bottom, the three estimated gyro biases settling near their dashed true values of 2, minus 1.5 and 1 milliradians per second.
   :width: 100%

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - Record the bias estimates with
     ``ResultsFormat(estimated_sensor_biases=True)``. They are listed sensor by
     sensor, in the order of ``ADCSSubsystem(sensors=[...])``, for every
     sensor with ``estimate_bias=True``: three values for a gyroscope or
     magnetometer, two for a fine Sun or fine Earth sensor, and one for a
     coarse Sun sensor. ``estimate_bias`` has no effect on a star tracker.
   - ``EstimatedBiasPlot`` draws each estimate with the sensor's configured
     bias as a dashed line.
   - The augmented covariance is
     :math:`(6 + n_\text{bias}) \times (6 + n_\text{bias})`, ordered as
     attitude, rate, then biases. Further blocks for inertia, residual dipole
     and external torque come after the biases; see the
     :doc:`attitude estimator API page <../backends/hardware/estimator>`.
     ``ResultsFormat(estimated_covariance=True)`` records the whole matrix,
     flattened row by row; reshape each sample to a square matrix and take
     the square root of its diagonal to plot each state's 1-sigma, for
     example the bias uncertainties.

.. [#biasstate] Gyro-bias estimation is a standard part of the MEKF: E. J.
   Lefferts, F. L. Markley and M. D. Shuster, "Kalman Filtering for
   Spacecraft Attitude Estimation," *Journal of Guidance, Control, and
   Dynamics* 5(5):417–429, 1982.
   `doi:10.2514/3.56190 <https://doi.org/10.2514/3.56190>`__; F. L. Markley
   and J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination
   and Control*, Springer, 2014, ch. 6. The classic MEKF estimates the bias
   with a gyro-driven model, where the bias-corrected gyro reading propagates
   the attitude. GenADCS instead keeps the rate as a filter state and
   augments that filter with the bias, so the gyro stays a measurement.
