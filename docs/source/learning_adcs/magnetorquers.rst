Magnetorquer
============

.. image:: ../_static/learning_adcs/actuators/geodynamo_between_reversals.gif
   :alt: Illustration of Earth's magnetic field lines.
   :width: 55%
   :align: center

Geodynamo field lines, `Wikimedia Commons <https://commons.wikimedia.org/w/index.php?curid=1712490>`_
(public domain).

A magnetorquer creates a magnetic dipole :math:`\mathbf m^{\mathcal B}`. Its torque
comes from the local field :math:`\mathbf B^{\mathcal B}`:

.. math::

   \boldsymbol\tau_{\mathrm{MTQ}}^{\mathcal B}
   = \mathbf m^{\mathcal B}\times\mathbf B^{\mathcal B}.

See the ``Magnetorquer`` actuator in :doc:`../backends/hardware/actuators`.
The cross product gives torque perpendicular to the field, so there is no
instantaneous torque along :math:`\mathbf B^{\mathcal B}`.
The simple ``BDot`` controller commands
:math:`\mathbf m^{\mathcal B}=-K\dot{\mathbf B}^{\mathcal B}`
to slow a tumbling spacecraft; see :doc:`../backends/hardware/controllers`.
The field changes along the orbit, so the available torque direction changes
too.

The example gives a 4 kg 3U CubeSat three magnetorquers (0.2 A·m² each, one
per body axis) and a magnetometer, and starts it spinning at 0.08 rad/s
(4.58 °/s) about its body :math:`x` axis on a 500 km, 45° orbit, in the
IGRF-14 field. B-dot with :math:`K = 5\times10^{4}` runs once per second.
The plot covers one orbit (90 minutes). The animation shows the first 30
minutes.

.. raw:: html

   <video class="adcs-video" autoplay muted loop playsinline width="80%"
          aria-label="A spinning 3U CubeSat above Earth slowing down under B-dot magnetorquer control.">
     <source src="../_static/learning_adcs/actuators/magnetorquer.mp4" type="video/mp4">
   </video>

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/actuators/magnetorquers.py

      # save the figures and 3-D replays, and render the videos
      python GenADCS/examples/learning_adcs/actuators/magnetorquers.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/actuators/magnetorquers.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/actuators/magnetorquers.py
   :start-at: # One magnetorquer per body axis
   :end-before: # ---------------------------------------------------------------- numbers

.. image:: ../_static/learning_adcs/actuators/magnetorquer_rates.png
   :alt: Top, the body x rate falls from 0.08 rad/s to near zero in about 50 minutes, while small y and z rates oscillate and die out. Bottom, the commanded y and z dipoles oscillate up to about 0.09 A m squared and shrink as the spin slows; the x dipole stays near zero.
   :width: 80%
   :align: center

The spin rate falls from 4.58 °/s to 2.92 °/s after 15 minutes, 1.18 °/s
after 30 minutes, and below 0.5 °/s after 40 minutes. After one hour it is
0.12 °/s, and it stays near that level for the rest of the orbit: B-dot slows
the spacecraft until it turns roughly with the field, but cannot bring it
fully to rest.

The commanded dipole along :math:`x`, the spin axis, stays near zero. Spin
about :math:`x` changes only the field's :math:`y` and :math:`z`
components, so :math:`\dot{\mathbf B}` and the commanded dipole lie in the
:math:`y`–:math:`z` plane. The largest command is about 0.09 A·m², well
inside the 0.2 A·m² limit, and the field of 21 to 46 μT turns it into at most
:math:`2.3\times10^{-6}` N·m of torque. The ripple in the dipole is
magnetometer noise, amplified by the derivative in B-dot.

The Python, C++ and Rust backends give the same rates. The peak torque and
dipole differ in the third digit (:math:`2.24\times10^{-6}` N·m and
0.089 A·m² on C++).

.. admonition:: Tips and tricks
   :class: tutorial-tip

   B-dot uses magnetometer readings; one torquer along each body axis makes
   the full three-dimensional dipole available. Controllers run inside an
   ``ADCSStateMachine`` mode, so the same model runs on every backend:

   .. code-block:: python

      adcs = ADCSSubsystem(
          magnetorquers=magnetorquers,
          sensors=[magnetometer],
          state_machine=ADCSStateMachine(
              initial="detumble",
              modes=[ADCSMode("detumble", goal=NoGoal(), controller=BDot(gain=5e4))],
          ),
      )

   ``ResultsFormat(magnetic_field=True)`` records the field in the inertial
   frame; rotate it into the body with
   ``Quaternion(q).inertial_to_body(b)`` before taking
   :math:`\mathbf m\times\mathbf B`.
