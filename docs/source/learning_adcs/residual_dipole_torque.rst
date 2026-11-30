Residual Dipole Torque
======================

.. raw:: html

   <video class="adcs-video" autoplay muted loop playsinline width="80%"
          aria-label="A 3U CubeSat initially at rest starts rotating under residual magnetic torque, in the GenADCS 3-D viewer.">
     <source src="../_static/learning_adcs/disturbance_torques/residual_dipole.mp4" type="video/mp4">
   </video>

A residual magnetic dipole interacts with Earth's magnetic field:

.. math::

   \boldsymbol{\tau}^{\mathcal{B}}
   = \mathbf{m}^{\mathcal{B}} \times \mathbf{B}^{\mathcal{B}}.

This is the law used by
:doc:`StaticResidualDipoleModel <../backends/dynamics/residual_dipole_model>`,
with :math:`\mathbf{m}` in A·m² and :math:`\mathbf{B}` in tesla. The dipole
can come from magnetized materials and hysteresis, or from currents in
spacecraft electronics.

Here a 3U CubeSat at 500 km carries a residual dipole of 0.01 A·m² along its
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
   :start-at: geometry = SatelliteGeometry
   :end-before: run = result.satellites

Torque and rate
---------------

Along this orbit the field strength is 20.9 to 23.6 µT. The torque starts at
209 nN m and peaks at 210 nN m; its :math:`x` component is always zero,
because :math:`\mathbf m \times \mathbf B` is perpendicular to the dipole. As
the spacecraft turns and the field direction changes along the orbit, the
torque changes direction too. After 900 s the body rate is 0.31 °/s.

.. code-block:: python

   fig, _ = plot(result,
                 MagneticTorquePlot(title="Residual dipole torque (body frame)"),
                 BodyAngularRatePlot(title="Body angular rate"))

.. image:: ../_static/learning_adcs/disturbance_torques/residual_dipole_torque.png
   :alt: Top, residual dipole torque components of up to about 200 nN m about body y and z, with zero about x. Bottom, body rates growing from zero to a few thousandths of a radian per second.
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
