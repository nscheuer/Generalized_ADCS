Noise
=====

Every real sensor reading wanders around the true value. The simplest model,
and the one GenADCS sensors use, is additive white Gaussian noise: each
sample gets an independent random error

.. math::

   \tilde{\mathbf y}_k = \mathbf y_k + \boldsymbol\eta_k,
   \qquad \boldsymbol\eta_k \sim \mathcal N(\mathbf 0, \boldsymbol\Sigma).

:math:`\boldsymbol\Sigma` is the noise covariance (written :math:`\boldsymbol\Sigma` so that
:math:`\mathbf R` stays the rotation matrix of Unit 1). For three axes with the same
standard deviation :math:`\sigma` and no correlation,
:math:`\boldsymbol\Sigma = \sigma^2\mathbf I`. Every GenADCS sensor takes its noise as
this covariance matrix (``noise=``; a scalar ``noise_variance`` for the
one-output coarse Sun sensor), in the units of the reading squared (for the
star tracker, rad² of small rotation angles about the tracker axes). See
:doc:`../backends/hardware/sensors`.

Gyro datasheets give white rate noise as an angle random walk (ARW)
coefficient :math:`N` instead of a per-sample :math:`\sigma`. A gyro that
averages its rate over each sample interval :math:`\Delta t` has

.. math::

   \sigma = \frac{N}{\sqrt{\Delta t}},

with :math:`N` in rad/√s. For example, 0.01 °/s per sample at 1 Hz is
:math:`N` = 0.01 °/√s = 0.6 °/√h, and the 0.05 °/s at 1 Hz in the
:doc:`gyroscopes` lesson is 3 °/√h. Typical values are about 0.1–0.5 °/√h
for MEMS gyros and about 0.01 °/√h for fiber-optic gyros. On an Allan
deviation plot, ARW is the slope −1/2 line and rate random walk (the
bias random walk of :doc:`sensor_bias`) the slope +1/2 line [1]_ [2]_.
GenADCS takes the per-sample :math:`\sigma`, so changing the sample interval
at a fixed :math:`\sigma` changes the effective ARW.

Three noise levels
------------------

The example spins a 3U CubeSat steadily at 0.02 rad/s about its body
:math:`x` axis. It carries three otherwise identical gyroscopes with
:math:`\sigma` = 0.0002, 0.001 and 0.003 rad/s per sample, all sampled every
0.2 s for 100 s.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_sensors/sensor_noise.py

      # save the figures
      python GenADCS/examples/learning_adcs/attitude_sensors/sensor_noise.py --save out

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_sensors/sensor_noise.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_sensors/sensor_noise.py
   :start-at: sigmas = (0.0002
   :end-before: run = result.satellites

.. image:: ../_static/learning_adcs/attitude_sensors/noise_sigma.png
   :alt: Gyroscope x readings around a true rate of 0.02 rad/s. The reading with sigma 0.0002 rad/s stays close to the true rate; the one with sigma 0.003 rad/s scatters by up to about 0.01 rad/s.
   :width: 100%

The standard deviation of (reading − true rate) over the 501 samples is
0.00020, 0.00097 and 0.00294 rad/s on the :math:`x` axis: each sensor
reproduces its :math:`\sigma`. About two readings in three fall within
:math:`\pm\sigma` of the truth, and almost all within :math:`\pm 3\sigma`.

Correlated noise
----------------

Off-diagonal terms of :math:`\boldsymbol\Sigma` make the errors on different axes
move together. The ``Noise`` class (:doc:`../backends/noise/noise`) draws
samples from any covariance matrix:

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_sensors/sensor_noise.py
   :language: python
   :start-at: covariances = {
   :end-before: print(f"{name}: R =

.. image:: ../_static/learning_adcs/attitude_sensors/noise_covariance.png
   :alt: Two scatter plots of 2000 noise samples. On the left the independent samples form a round cloud; on the right the correlated samples form an ellipse along the diagonal.
   :width: 90%
   :align: center

With :math:`R_{12} = 0.8`, the sample covariance of 2000 draws is 0.79, and
the cloud stretches along the diagonal: a positive error on one axis usually
comes with a positive error on the other. A sensor can behave like this when
one physical error source affects two of its outputs.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - Pass a different ``seed`` to ``simulate(..., seed=k)`` for a new noise
     sequence. The same seed repeats a run exactly. Python and Rust draw the
     same sequence; the C backend draws a different one. On C, sensor
     :math:`i` uses ``seed + i``, so runs with consecutive seeds share noise
     between sensors; space seeds far apart when you compare runs with
     several sensors.
   - Several sensors of one kind are recorded side by side:
     ``run.gyroscope_reading`` has three columns per gyroscope, in the order
     they were given to ``ADCSSubsystem``. ``run.gyroscope_clean`` holds the
     same measurement without noise or bias.
   - ``GaussianWhiteNoise``, ``GaussMarkovNoise``, ``FlickerNoise``,
     ``QuantizationNoise`` and ``UniformNoise`` (:doc:`../backends/noise/index`)
     only hold noise parameters in GenADCS 0.3.0: sensors take a covariance
     matrix. A nonzero reaction wheel ``noise`` is not yet supported in
     simulation.

.. [1] IEEE Std 952-1997, *IEEE Standard Specification Format Guide and Test
   Procedure for Single-Axis Interferometric Fiber Optic Gyros*, 1997.
.. [2] R. L. Farrenkopf, "Analytic Steady-State Accuracy Solutions for Two
   Common Spacecraft Attitude Estimators," *Journal of Guidance and Control*,
   1(4), 282–284, 1978.
