Magnetorquer-Only Control
=========================

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_control/magnetorquer_lovera.gif" alt="A 3U CubeSat slowly turns toward the ghosted target attitude over three orbits, using magnetorquers alone, with the camera fixed in inertial space." style="width:80%;">

Three magnetorquers can steer a spacecraft without reaction wheels, but each
instantaneous control torque must be perpendicular to the local magnetic
field: :math:`\boldsymbol{\tau}=\boldsymbol{m}\times\boldsymbol{B}`.
As the spacecraft orbits, the field direction changes and the missing
torque direction becomes available at other times. The
``Lovera`` controller (Lovera and Astolfi's magnetic attitude controller [1]_)
uses this changing field to reduce pointing error. It first asks for a PD
torque,

.. math::

   \boldsymbol\tau_{\mathrm{des}}
   =-\left(\varepsilon^2K_p\,\mathbf e_q+\varepsilon K_d\,\boldsymbol\omega_e\right),

where :math:`\mathbf e_q` is the attitude error, :math:`\boldsymbol\omega_e`
the rate error and :math:`\varepsilon` a small two-time-scale parameter.
Lovera and Astolfi prove almost-global stability only for
:math:`\varepsilon` in some interval :math:`(0,\varepsilon^*)`; with
:math:`\varepsilon=1`, as here, there is no such guarantee and the gains alone
set the behavior. It then commands the
dipole that produces the part of that torque perpendicular to the measured
field:

.. math::

   \mathbf m=\frac{\mathbf B\times\boldsymbol\tau_{\mathrm{des}}}{\lVert\mathbf B\rVert^2}.

The controller reads the field from a magnetometer, so the satellite carries
one. See :doc:`../backends/hardware/controllers/index` and
:doc:`../backends/hardware/actuators`.

The 4 kg 3U CubeSat has three magnetorquers along its body axes, 5 mA·m² each,
and no other actuators. It starts at rest, 90° from a fixed inertial target,
in a circular orbit inclined 45° at about 690 km altitude. No disturbance
torques act. The run lasts 18,000 s, just over three 5918 s orbits.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_control/magnetorquer_only_control.py

      # save the figure and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/attitude_control/magnetorquer_only_control.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_control/magnetorquer_only_control.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_control/magnetorquer_only_control.py
   :start-at: # Three magnetorquers along the body axes
   :end-before: # ---------------------------------------------------------------- numbers

Results
-------

The boresight (body +z) error falls from 90° to 28.5° after one orbit, 9.3°
after two and 3.9° after three. The whole-attitude error follows closely and
ends at 4.4°. The decline comes in steps: it is fastest when the field
direction lets the magnetorquers push in the direction the error needs, and
it stalls when it does not. The commanded dipole peaks at 3.56 mA·m² at the
start and stays below 0.2 mA·m² after the first 1000 s, so the magnetorquers
never reach their limit.

.. image:: ../_static/learning_adcs/attitude_control/magnetorquer_lovera.png
   :alt: Top and middle, the boresight and whole-attitude errors fall in steps from 90 degrees to about 4 degrees over three orbits. Bottom, the commanded dipole starts near minus 3.6 mA m squared on x and then stays small, with a brief swing about every half orbit.
   :width: 80%
   :align: center

Magnetic control can need many orbits to settle, especially when disturbance
torques are present. The gains (:math:`K_p=2\times10^{-7}` N·m and
:math:`K_d=5\times10^{-4}` N·m·s on each axis, :math:`\varepsilon=1`) and the
dipole limit are chosen for this inertia and orbit. Other hardware and
disturbance models may need different values. With larger gains, this run
swings back and forth instead of settling within three orbits. The ratio
:math:`K_d/K_p` sets how well damped the response is; raising :math:`K_p`
without raising :math:`K_d` makes it swing more.

.. admonition:: Other magnetic controllers
   :class: tutorial-tip

   ``Wisniewski`` is another magnetorquer-only attitude controller; it
   crosses the PD command with the unit field direction,
   :math:`\mathbf m=\hat{\mathbf B}\times\boldsymbol\tau_{\mathrm{des}}`
   with :math:`\boldsymbol\tau_{\mathrm{des}}=-(K_p\mathbf e_q+K_d\boldsymbol\omega_e)`.
   Its gains act directly on the dipole, so :math:`\boldsymbol\tau_{\mathrm{des}}`
   is a scaled command in A·m², not a torque; the realized torque is
   :math:`\lVert\mathbf B\rVert\,\boldsymbol\tau_{\mathrm{des},\perp}`, its
   part perpendicular to the field times the field strength.
   ``BDot`` and ``BCross`` damp body rates (see :doc:`detumbling`; the
   B-cross law is analyzed in [2]_), and
   ``MagSpin`` points one axis by spinning about it. When reaction wheels are
   also on board, an ``AttitudeController`` with ``HoganSchaubManagement``
   uses the magnetorquers to unload wheel momentum; see
   :doc:`momentum_dumping`.

.. [1] M. Lovera and A. Astolfi, “Spacecraft Attitude Control Using Magnetic
   Actuators,” *Automatica*, 40(8), 1405–1414, 2004.
   `doi:10.1016/j.automatica.2004.02.022 <https://doi.org/10.1016/j.automatica.2004.02.022>`__.

.. [2] G. Avanzini and F. Giulietti, “Magnetic Detumbling of a Rigid
   Spacecraft,” *Journal of Guidance, Control, and Dynamics*, 35(4),
   1326–1334, 2012.
   `doi:10.2514/1.53074 <https://doi.org/10.2514/1.53074>`__.
