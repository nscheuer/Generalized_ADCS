Residual Dipole Torque
======================

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/disturbance_torques/residual_dipole.gif" alt="A 3U CubeSat initially at rest starts rotating under residual magnetic torque, in the GenADCS 3-D viewer." style="width:80%;">

A residual magnetic dipole interacts with Earth's magnetic field:

.. math::

   \boldsymbol{\tau}^{\mathcal{B}}
   = \mathbf{m}^{\mathcal{B}} \times \mathbf{B}^{\mathcal{B}}.

This is the law used by
:doc:`StaticResidualDipoleModel <../backends/dynamics/residual_dipole_model>`,
with :math:`\mathbf{m}` in A·m² and :math:`\mathbf{B}` in tesla. The dipole
can come from magnetized materials and hysteresis, or from currents in
spacecraft electronics.

Here a 3U CubeSat on a circular, equatorial (:math:`i = 0°`) 500 km orbit
carries a residual dipole of 0.01 A·m² along its
body :math:`x` axis, and the IGRF-14 model gives the field. The spacecraft
starts with zero angular velocity, and the residual dipole is its only torque.
Because the dipole is not aligned with the field, the torque acts from the
first instant and sets the spacecraft rotating.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/disturbance_torques/residual_dipole_torque.py

      # save the figure and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/disturbance_torques/residual_dipole_torque.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/disturbance_torques/residual_dipole_torque.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/disturbance_torques/residual_dipole_torque.py
   :start-at: # The residual dipole torque uses only
   :end-before: run = result.satellites

Torque and rate
---------------

Over these 900 s (one sixth of an orbit) the field strength is 21.0 to
23.7 µT; over a full equatorial orbit it reaches about 33 µT. The torque
starts at 209 nN m and peaks at 211 nN m; its :math:`x` component is always
zero, because :math:`\mathbf m \times \mathbf B` is perpendicular to the
dipole.

The torque swings the dipole toward the field, like a compass needle. In this
run the angle between :math:`\mathbf m` and :math:`\mathbf B` falls from 100°
at the start to 18° at 840 s, and the torque falls from 209 to 74 nN m. There
is no damping, and the field direction turns along the orbit, so the motion
does not settle. After 900 s the body rate is 0.31 °/s.

In a polar or sun-synchronous orbit the field, and with it the torque, can be
about 1.5 times stronger.

.. code-block:: python

   fig, _ = plot(result,
                 MagneticTorquePlot(title="Residual dipole torque (body frame)"),
                 BodyAngularRatePlot(title="Body angular rate"))

.. image:: ../_static/learning_adcs/disturbance_torques/residual_dipole_torque.png
   :alt: Top, residual dipole torque components about body y and z, with zero about x; the magnitude starts near 210 nN m and falls to about 75 nN m by 840 s as the dipole swings toward the field. Bottom, body rates growing from zero to a few thousandths of a radian per second.
   :width: 80%
   :align: center

.. admonition:: Tips and tricks
   :class: tutorial-tip

   Record the magnetic torque and the field with
   ``ResultsFormat(magnetic_torque=True, magnetic_field=True)``. The torque is
   in body coordinates; the field is in inertial coordinates:

   .. code-block:: python

      run = result.satellites["sat_000"]
      run.magnetic_torque   # N m, body frame
      run.magnetic_field    # T, inertial frame
