Drag Torque
===========

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/disturbance_torques/drag_torque.gif" alt="A 3U CubeSat turning its long axis toward its flight direction under drag torque, in the GenADCS 3-D viewer." style="width:80%;">

Atmospheric drag acts on the spacecraft's surfaces. When the center of pressure
and center of mass differ, it also produces a torque. Here we follow that torque
for six and a half minutes. Drag force on the orbit is covered in :doc:`sgp4_drag`.

For each face that meets the flow, GenADCS applies the force
:math:`-\tfrac12 \rho v^2 C_D A \cos\theta \,\hat{\mathbf v}` at the face
center, where :math:`\rho` is the atmospheric density, :math:`A` the face
area, :math:`\hat{\mathbf v}` the unit vector of the spacecraft's velocity
relative to the co-rotating atmosphere,
:math:`\mathbf v_\text{rel} = \mathbf v - \boldsymbol\omega_E\times\mathbf r`,
:math:`v = \lVert\mathbf v_\text{rel}\rVert`, and :math:`\theta` the angle
between the outward face normal and :math:`\hat{\mathbf v}`; faces with
:math:`\cos\theta > 0` are windward. The torque is
the sum of each moment arm (face center minus center of mass) crossed with
its face force. See :doc:`../backends/dynamics/drag_model`.

On an illustrative circular, equatorial (:math:`i = 0°`) orbit at 300 km, the
10 × 10 × 30 cm 3U body starts 45°
from its flight direction, without a spin. Its center of mass is offset 2 cm
along the long axis, toward the front, and drag is its only applied torque.
The density comes from the NRLMSISE-00 atmosphere model, with the solar flux
and geomagnetic indices fixed at F10.7 = 150 sfu and Ap = 4. Real density, and
with it the drag torque, changes severalfold over the solar cycle; see
:doc:`comparing_disturbance_torques`. This simple model
shows the first turn toward the flow, without rotational damping.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/disturbance_torques/drag_torque.py

      # save the figure and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/disturbance_torques/drag_torque.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/disturbance_torques/drag_torque.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/disturbance_torques/drag_torque.py
   :start-at: # Six outward-facing panels
   :end-before: class LongAxisToVelocityPlot

.. admonition:: Geometry tip
   :class: tutorial-tip

   Specify a drag coefficient for each panel in the geometry. The script uses
   :math:`C_D=2.2` [2]_, a conventional whole-body free-molecular value applied
   here to each panel; practical values range from about 2 to 4 [1]_. A
   panel's ``orientation`` is a
   (roll, pitch, yaw) rotation, in radians, of a :math:`+z` normal. Only its
   outward side meets the flow, so a closed body needs one panel per face.

   .. code-block:: python

      panel = SatellitePanel(position=(0.0, 0.0, 0.15), orientation=(0.0, 0.0, 0.0),
                             dimensions=(0.1, 0.1), cd=2.2)

   See :doc:`../backends/hardware/satellite_geometry`.

.. [1] D. L. Oltrogge and K. Leveque, `An Evaluation of CubeSat Orbital Decay
   <https://digitalcommons.usu.edu/smallsat/2011/all2011/48/>`_,
   Small Satellite Conference, SSC11-VII-2 (2011).

.. [2] D. A. Vallado, *Fundamentals of Astrodynamics and Applications*,
   4th ed., Microcosm Press, 2013, Sec. 8.6.

Plots
-----

The script records the inertial velocity and the drag torque
(``ResultsFormat(satellite_velocity=True, aerodynamic_torque=True)``), and a
small custom panel measures the angle between the body :math:`z` axis and the
velocity. The dashed line is a second, torque-free run from the same start:
its attitude stays fixed in inertial space while the velocity turns with the
orbit, so the angle grows from 45° to 70.9°. With drag, the long axis swings
toward the flow and is 4.1° from it after 390 s. The torque peaks at about
610 nN m and acts only about body :math:`x`, the orbit normal.

.. code-block:: python

   fig, _ = plot([with_drag, without_drag], alignment,
                 AerodynamicTorquePlot(title="Drag torque (body frame)"))

.. image:: ../_static/learning_adcs/disturbance_torques/drag_torque.png
   :alt: Top, the angle between the long axis and the velocity falls from 45 to 4 degrees with drag, and rises to 71 degrees without it. Bottom, the drag torque about body x peaks near 610 nN m and falls toward zero as the axis aligns.
   :width: 80%
   :align: center

.. admonition:: Tips and tricks
   :class: tutorial-tip

   Every recorded torque is an array on the result, one row per sample, in
   body coordinates:

   .. code-block:: python

      run = with_drag.satellites["sat_000"]
      run.aerodynamic_torque   # N m, shape (samples, 3)

   The torque model can also be evaluated directly, outside a simulation:

   .. code-block:: python

      torque_b = drag.evaluate(position_i, velocity_i, q_b_from_i, epoch_jd, environment)
