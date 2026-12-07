Underactuated Control: 3+1
==========================

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_control/underactuated_control.gif" alt="A 3U CubeSat with three magnetorquers and one reaction wheel tracks a ground coordinate." style="width:80%;">

A spacecraft is *underactuated* when it cannot make torque about every axis
at every instant. The 3+1 architecture pairs three magnetorquers with a
single reaction wheel. The wheel gives fast, precise torque about its axis
:math:`\hat{\mathbf a}`. The magnetorquers make torque
:math:`\boldsymbol{\tau}=\boldsymbol{m}\times\boldsymbol{B}`, which spans the
plane perpendicular to the local magnetic field, as in
:doc:`magnetorquer_only_control`. Together they have full three-axis
authority whenever the wheel axis is not perpendicular to the field
(:math:`\hat{\mathbf a}\cdot\mathbf B\ne0`); a 3+1 is underactuated only
when :math:`\hat{\mathbf a}\perp\mathbf B`, and its authority is weak when
:math:`|\hat{\mathbf a}\cdot\hat{\mathbf B}|` is near zero. A 3+1 can track a
target, such as a ground location offset from nadir,
with far less hardware than a full set of three or four wheels. This
architecture is discussed in [1]_.

The single wheel also complicates momentum management. Its momentum lies
along one body axis, and the magnetorquers can only unload it while that
axis is not along the field, so unloading is intermittent or costs some
pointing accuracy; a 3+1 must still unload against secular disturbances [1]_.
In GenADCS, ``HoganSchaubManagement`` with ``mtq_gain`` above zero gives the
magnetorquers to the dump law and leaves the ``LPAllocator`` only the
wheels, which would leave a 3+1 with one control axis. This example has no
disturbance torques and keeps the default ``NoDesaturation`` stage, so the
wheel is not unloaded. Compare :doc:`momentum_dumping`, where three wheels
and three magnetorquers point and unload at the same time.

LP Torque Allocation
--------------------

The ``LPAllocator`` splits the desired control torque
:math:`\boldsymbol{\tau}_{\mathrm{des}}` between the single reaction wheel
and the three magnetorquers by solving a linear program at each control step
(via ``allocate_lp``). It maximizes the achievable torque magnitude along the
desired direction :math:`\hat{\boldsymbol{\tau}}_{\mathrm{des}}` (up to
:math:`\|\boldsymbol{\tau}_{\mathrm{des}}\|`) subject to the wheel's torque
limit, the magnetorquers' dipole limits, and the instantaneous magnetic-field
constraint :math:`\boldsymbol{\tau}_{\mathrm{mtq}}=\boldsymbol{m}\times\boldsymbol{B}`,
so the applied torque remains colinear with :math:`\boldsymbol{\tau}_{\mathrm{des}}`.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_control/underactuated_control.py

      # save the figure and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/attitude_control/underactuated_control.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_control/underactuated_control.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_control/underactuated_control.py
   :start-at: # 3+1 actuators:
   :end-before: # ---------------------------------------------------------------- numbers

Results
-------

With three 0.2 A·m² magnetorquers and one CubeWheel Small+ reaction wheel along
body +x, the 3U CubeSat slews from an initial attitude error of 115.20° down
to 0.04° over 3600 s while keeping wheel torque (0.006 mN·m peak) well within
its 2.3 mN·m limit and saturating the magnetorquers at 200 mA·m² during the
initial slew.

.. image:: ../_static/learning_adcs/attitude_control/underactuated_control.png
   :alt: Top, whole-attitude error over time. Middle, commanded reaction wheel torque. Bottom, commanded magnetic dipole on x, y, and z.
   :width: 80%
   :align: center

.. [1] N. Scheuer, P. McKeen, and K. Cahoy, “One Wheel Is Enough: Control
   Strategies for the 3+1 Actuator Architecture Across Small Satellite
   Mission Profiles,” 77th International Astronautical Congress (IAC 2026),
   Antalya, Türkiye, 5–9 October 2026, IAC-26-B4.6A.2.
