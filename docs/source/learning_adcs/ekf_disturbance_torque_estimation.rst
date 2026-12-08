EKF with Disturbance Torque Estimation
======================================

This example uses the same noisy sensors and gyro bias estimator as the
previous page. A residual dipole and gravity gradient act on the satellite,
but this time the filter has no model of either. Instead it estimates a
three-axis external torque :math:`\boldsymbol\tau_\text{ext}` in the body
frame and adds it to Euler's equations when it predicts the rate:

.. math::

   J\dot{\boldsymbol\omega} = \boldsymbol\tau_\text{ext} - \boldsymbol\omega \times J\boldsymbol\omega .

Switching on the torque states is what makes the filter integrate Euler's
equations with the known inertia; with only bias states it uses the
constant-rate model of the earlier pages. Because the dynamics now explain
most of the rate change, ``acceleration_psd`` can be as small as
:math:`10^{-9}\ \text{rad}^2/\text{s}^3`.

This is how a filter can absorb disturbances it does not model in detail:
drag, solar pressure, an unknown dipole or a misjudged inertia all show up as
an "extra" torque. The augmented MEKF begins with a zero torque estimate and
an uncertainty of 5 µN·m per axis, and updates the three torque components
from the measured motion.

Here the "unknown" torque is the sum of gravity gradient and a residual
dipole of [0.04, −0.03, 0.02] A·m². In the body frame of the tumbling
satellite it changes direction all the time, with a magnitude between
0.18 and 2.04 µN·m.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_estimation/ekf_disturbance_torque_estimation.py

      # save the figure
      python GenADCS/examples/learning_adcs/attitude_estimation/ekf_disturbance_torque_estimation.py --save out

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_estimation/ekf_disturbance_torque_estimation.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_estimation/ekf_disturbance_torque_estimation.py
   :start-at: # The true torques:
   :end-before: run = result.satellites

The torque estimate follows the true torque, but about 30 s late: the
filter sees a torque only after it has changed the rate by more than the gyro
noise. Over the second half of the 1500 s run the torque error averages
0.81 µN·m against a mean true magnitude of 1.44 µN·m (about 0.6 µN·m once the
30 s lag is removed), the attitude error averages 1.5° (up to 3.5°), and the
gyro bias ends at [1.93, −1.28, 1.03] mrad/s against the true
[2.0, −1.5, 1.0] mrad/s.

``external_torque_psd`` sets how fast the filter lets the torque estimate
change. Here it is :math:`10^{-14}\ (\text{N·m})^2/\text{s}`: ten times smaller
makes the estimate lag more, and ten times larger makes it noisier. Both gave
a larger average torque error in this run.

The plots show attitude angle error, gyro bias, and the true and estimated
body torque. The true values are available only because this is a simulation.

.. image:: ../_static/learning_adcs/attitude_estimation/ekf_disturbance_torque_estimation.png
   :alt: Three panels over 1500 s. Top, attitude error mostly between 0.5 and 4 degrees. Middle, gyro bias estimates settling near their dashed true values. Bottom, the three estimated body torque components following the dashed true torques, which swing between about minus 2 and plus 2 micronewton meters, with a visible delay.
   :width: 100%

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - Switch the torque states on with ``estimate_external_torque=True`` and
     record them with ``ResultsFormat(estimated_external_torque=True)``.
   - ``EstimatedExternalTorquePlot`` uses the recorded ``total_torque`` (or
     the sum of the individual torques you record) as the true value, so also
     set ``total_torque=True``. ``total_torque`` holds the environmental
     torques only (gravity gradient, drag, solar pressure and residual
     dipole), without thruster, magnetorquer or wheel torques.
   - An external-torque estimate and a residual-dipole estimate can explain
     the same motion. Estimate one or the other unless the sensors and the
     orbit give the filter a way to tell them apart.
