EKF with Residual Dipole Estimation
===================================

This example keeps the noisy sensors and gyro bias estimation from the
previous page. The satellite now has a fixed residual magnetic dipole of
[0.04, −0.03, 0.02] A·m² in the body frame (0.054 A·m² in magnitude), on
the large side for a CubeSat so that its effect is easy to see [#inamori]_.
Its interaction with Earth's magnetic field produces a torque

.. math::

   \boldsymbol\tau = \mathbf m \times \mathbf B

that changes the satellite's motion (see :doc:`residual_dipole_torque`).
Over the 25-minute run the body rate changes from 1.01 °/s to as much as
1.72 °/s, ending at 1.32 °/s.

The augmented MEKF predicts how the rate changes with Euler's equations,
using the spacecraft's inertia and the torque from its own dipole estimate
and the field model. It does so because the dipole states are switched on;
with only bias states, as on the previous page, it uses the constant-rate
model. Because the dynamics explain most of the rate change,
``acceleration_psd`` can be as small as
:math:`10^{-9}\ \text{rad}^2/\text{s}^3` here.
It starts with a zero dipole estimate, an uncertainty of 0.1 A·m² per axis,
and updates the three components alongside attitude, rate, and gyro bias.
When the predicted rate change disagrees with what the gyro and the
direction sensors show, part of the correction goes into the dipole.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_estimation/ekf_residual_dipole_estimation.py

      # save the figure
      python GenADCS/examples/learning_adcs/attitude_estimation/ekf_residual_dipole_estimation.py --save out

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

The true dipole goes into ``DynamicsConfig`` as a
:doc:`StaticResidualDipoleModel <../backends/dynamics/residual_dipole_model>`;
the filter's dipole states are switched on with
``estimate_residual_dipole=True``:

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_estimation/ekf_residual_dipole_estimation.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_estimation/ekf_residual_dipole_estimation.py
   :start-at: # The true residual dipole acts
   :end-before: run = result.satellites

After 600 s the dipole estimate is [0.039, −0.031, 0.021] A·m², and at the
end of the 1500 s run it is [0.040, −0.031, 0.020] A·m². The gyro bias
estimate ends at [1.92, −1.26, 1.03] mrad/s against the true
[2.0, −1.5, 1.0] mrad/s: the y component is still 0.24 mrad/s off. Over the
second half of the run the attitude error averages 1.2° (up to 2.6°).

The plots show attitude angle error, true versus estimated gyro bias, and
true versus estimated residual dipole. The true values are available only
because this is a simulation.

.. image:: ../_static/learning_adcs/attitude_estimation/ekf_residual_dipole_estimation.png
   :alt: Three panels over 1500 s. Top, attitude error mostly between 0.5 and 4 degrees after an initial spike near 8 degrees. Middle, the three gyro bias estimates settling near their dashed true values. Bottom, the three residual dipole estimates swinging during the first 200 s and then holding at their dashed true values of 0.04, minus 0.03 and 0.02 A m squared.
   :width: 100%

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - Record the dipole estimate with
     ``ResultsFormat(estimated_residual_dipole=True)``.
     ``EstimatedResidualDipolePlot`` draws it with the true dipole from the
     ``StaticResidualDipoleModel`` as dashed lines.
   - The dipole block comes after the bias block in the covariance:
     ``[attitude (3), rate (3), gyro bias (3), dipole (3)]`` here.
   - ``residual_dipole_psd`` lets the dipole estimate drift. Keep it small for
     a dipole you expect to be constant; raise it if the dipole changes, for
     example when a payload switches on.
   - The dipole can only be seen through the torque it makes, so the filter
     needs a good inertia. By default it uses the spacecraft's geometry; pass
     ``inertia=`` to give it a different (for example, a wrong) one.

.. [#inamori] For residual-dipole estimation and compensation on
   nano-satellites, see T. Inamori, N. Sako and S. Nakasuka, "Magnetic Dipole
   Moment Estimation and Compensation for an Accurate Attitude Control in
   Nano-Satellite Missions," *Acta Astronautica* 68(11–12):2038–2046, 2011.
   `doi:10.1016/j.actaastro.2010.10.022
   <https://doi.org/10.1016/j.actaastro.2010.10.022>`__
