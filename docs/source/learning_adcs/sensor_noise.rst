Noise
=====

Every real sensor reading wanders around the true value. The simplest model,
and the one GenADCS sensors use, is additive white Gaussian noise: each
sample gets an independent random error

.. math::

   \tilde{\mathbf y}_k = \mathbf y_k + \boldsymbol\eta_k,
   \qquad \boldsymbol\eta_k \sim \mathcal N(\mathbf 0, \mathbf R).

:math:`\mathbf R` is the noise covariance. For three axes with the same
standard deviation :math:`\sigma` and no correlation,
:math:`\mathbf R = \sigma^2\mathbf I`. Every GenADCS sensor takes its noise as
this covariance matrix (``noise=``; a scalar ``noise_variance`` for the
one-output coarse Sun sensor), in the units of the reading squared. See
:doc:`../backends/hardware/sensors`.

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

Off-diagonal terms of :math:`\mathbf R` make the errors on different axes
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
     same sequence; the C backend draws a different, statistically equivalent
     one.
   - Several sensors of one kind are recorded side by side:
     ``run.gyroscope_reading`` has three columns per gyroscope, in the order
     they were given to ``ADCSSubsystem``. ``run.gyroscope_clean`` holds the
     same measurement without noise or bias.
   - ``GaussianWhiteNoise``, ``GaussMarkovNoise``, ``FlickerNoise``,
     ``QuantizationNoise`` and ``UniformNoise`` (:doc:`../backends/noise/index`)
     only hold noise parameters in GenADCS 0.3.0: sensors take a covariance
     matrix. A nonzero reaction wheel ``noise`` is not yet supported in
     simulation.
