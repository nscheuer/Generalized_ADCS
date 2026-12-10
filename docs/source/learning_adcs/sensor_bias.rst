Bias
====

A bias is an offset that stays in the reading from one sample to the next:

.. math::

   \tilde{\mathbf y}_k = \mathbf y_k + \mathbf b_k + \boldsymbol\eta_k .

White noise :math:`\boldsymbol\eta_k` averages out; a bias
:math:`\mathbf b_k` does not. Every GenADCS sensor takes a ``bias`` in the
units of its reading (rad/s for a gyroscope, tesla for a magnetometer,
meters and m/s for GNSS; a scalar for the one-output coarse Sun sensor).
A plain vector is a constant bias; a bias model (``FixedBias``,
``RandomWalkBias``, ``LinearDrift`` or ``ScaleFactorError``) makes it change
during the run, and ``simulate()`` steps it with the sensor. The star tracker
is the exception: it ignores a constant ``bias`` and rejects a nonzero bias
model on all backends. See :doc:`../backends/hardware/sensors`.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_sensors/sensor_bias.py

      # save the figures
      python GenADCS/examples/learning_adcs/attitude_sensors/sensor_bias.py --save out

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

Bias integrates into drift
--------------------------

A spacecraft that knows its attitude only by integrating its gyro rates
integrates the gyro errors too. The example holds a 3U CubeSat still for one
hour with two gyroscopes, each sampled once per second. One has white noise
of 0.01 °/s per axis and no bias; the other has a constant bias of
0.01 °/s on every axis and practically no noise.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_sensors/sensor_bias.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_sensors/sensor_bias.py
   :start-at: rate_unit = np.deg2rad(0.01)
   :end-before: initial = State(

.. image:: ../_static/learning_adcs/attitude_sensors/bias_drift.png
   :alt: Integrated attitude error over one hour for a spacecraft at rest. With a constant bias the error grows in a straight line to about 62 degrees; with white noise of the same size it stays below about 1 degree.
   :width: 90%
   :align: center

After one hour the biased gyro has "turned" the spacecraft by 62.37°, which
is :math:`0.01\sqrt 3 \times 3601` degrees (the sum includes
:math:`t = 0`), close to :math:`0.01\sqrt 3 \times 3600 = 62.35°`: a bias
grows the attitude error linearly with time. The noisy gyro's error is only
0.84°. White noise integrates into a random walk (angle random walk), whose
per-axis spread grows with :math:`\sigma\sqrt{t\,\Delta t}` = 0.6°, so the
3-axis error is about :math:`\sqrt 3 \times 0.6 \approx 1.0°` RMS. That is
why attitude estimators estimate the gyro bias along with the attitude.

Bias that drifts: random walk
-----------------------------

Real biases change slowly with temperature and age. A common model is a
random walk: after a time step :math:`\Delta t` the bias changes by a
Gaussian step with standard deviation :math:`\sigma_b\sqrt{\Delta t}`, so the
spread after time :math:`t` is :math:`\sigma_b\sqrt{t}`. GenADCS's
``RandomWalkBias`` (:doc:`../backends/bias/bias`) takes the rate
``standard_deviation`` (:math:`\sigma_b`, in units per
:math:`\sqrt{\text{s}}`) and an ``initial_value``. The example gives three
otherwise noise-free gyros a random-walk bias each and records reading minus
clean, which is the bias:

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_sensors/sensor_bias.py
   :language: python
   :start-at: std_biases = (0.0, 1e-5, 3e-5)
   :end-before: run = result.satellites

.. image:: ../_static/learning_adcs/attitude_sensors/bias_sigma.png
   :alt: Gyro bias over one hour starting at 0.001 rad/s. With sigma_b 0 it stays constant; with 1e-5 it wanders between about 0.0002 and 0.0011 rad/s and ends near 0.0004 rad/s; with 3e-5 it wanders more widely, between about 0 and 0.004 rad/s, and ends near 0.0034 rad/s.
   :width: 90%
   :align: center

With :math:`\sigma_b = 10^{-5}` (rad/s)/√s the expected spread after one
hour is :math:`10^{-5}\sqrt{3600} = 0.0006` rad/s; this run ends at
0.00041 rad/s, 0.00059 rad/s below its start. With
:math:`\sigma_b = 3\times10^{-5}` the expected spread is 0.0018 rad/s.
These rates, 124 and 371 (°/h)/√h, are exaggerated so the drift is easy to
see. Set ``standard_deviation=0`` for a fixed offset.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - ``ResultsFormat(gyroscope_clean=True)`` records the measurement without
     bias or noise, and ``gyroscope_reading=True`` with both. Their difference
     is the sensor error.
   - ``estimate_bias=True`` on a sensor tells an augmented estimator to
     estimate that sensor's bias (see :doc:`ekf_bias_estimation`).
   - A nonzero reaction wheel ``bias`` is not yet supported in simulation.
