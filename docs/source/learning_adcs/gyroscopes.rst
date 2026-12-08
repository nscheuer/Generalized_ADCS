Gyroscope
=========

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_sensors/gyroscope_tumble.gif" alt="A 3U CubeSat tumbling near its intermediate inertia axis and flipping over, in the GenADCS 3-D viewer." style="width:80%;">

A gyroscope measures the body's angular velocity :math:`\boldsymbol{\omega}`.
By itself, it cannot determine absolute attitude; integrating its rate only
tracks relative rotation and accumulates drift from bias and noise.

The GenADCS ``Gyroscope`` (:doc:`../backends/hardware/sensors`) is a
three-axis rate sensor. Its reading is

.. math::

   \tilde{\boldsymbol\omega} = \mathbf R_{\mathcal S\leftarrow\mathcal B}\,\boldsymbol\omega
   + \mathbf b + \boldsymbol\eta,
   \qquad \boldsymbol\eta \sim \mathcal N(\mathbf 0, \boldsymbol\Sigma),

where :math:`\mathbf R_{\mathcal S\leftarrow\mathcal B}` is the mounting rotation (``orientation``
and ``misalignment``), :math:`\mathbf b` the constant ``bias`` and
:math:`\boldsymbol\Sigma` the ``noise`` covariance, all in rad/s units. The reading is
clipped at ``saturation_value``.

The example uses a deliberately poor gyro on the tumbling 3U CubeSat of the
:doc:`Dzhanibekov effect lesson <dzhanibekov_effect>`: 0.05 °/s white noise
per 1 s sample (an angle random walk of 3 °/√h, see :doc:`sensor_noise`)
and fixed axis offsets of 0.2, −0.15 and 0.1 °/s.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_sensors/gyroscopes.py

      # save the figure and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/attitude_sensors/gyroscopes.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_sensors/gyroscopes.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_sensors/gyroscopes.py
   :start-at: noise_sigma = np.deg2rad(0.05)
   :end-before: run = result.satellites

Rates, errors and drift
-----------------------

.. image:: ../_static/learning_adcs/attitude_sensors/gyroscope_rates.png
   :alt: Top, true and measured body rates during the tumble, with the measured curves slightly offset and noisy. Middle, the gyro error per axis scattered around its bias line. Bottom, the attitude error from integrating the gyro rates, rising to about 15 degrees after one minute, while integrating the true rates stays near zero.
   :width: 100%

Over the 180 s run, the mean gyro error is 0.199, −0.155 and 0.101 °/s,
the three biases, and its standard deviation is 0.04 to 0.05 °/s, the
white noise.

The bottom panel integrates the gyro rates from the true starting attitude,
the way a spacecraft without other sensors would propagate its attitude.
Integrating the true rates the same way stays within 0.15° of the truth, so
the error is from the gyro. With the gyro it reaches 15.2° after 65 s and is
11.2° after 180 s. The error does not simply grow in a straight line here,
because the spacecraft tumbles: a bias that is fixed in the body points in a
changing inertial direction, and part of its effect cancels. On a spacecraft
that holds still, the same bias would grow the error steadily (see
:doc:`sensor_bias`). This is why a gyroscope is combined with sensors that
measure attitude directly, such as a star tracker, and why estimators
estimate the gyro bias.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   Record the gyro with ``ResultsFormat(gyroscope_clean=True,
   gyroscope_reading=True)``. ``gyroscope_clean`` is the measurement without
   bias or noise (the true rate in sensor axes); ``gyroscope_reading`` is what
   the sensor reports. ``ADCSSubsystem(N=...)`` sets how many propagation
   steps pass between samples.

   .. code-block:: python

      run = result.satellites["sat_000"]
      error = run.gyroscope_reading - run.gyroscope_clean   # rad/s

   ``GyroscopePlot()`` from ``GenADCS.backends.shared.plotting`` plots both.
