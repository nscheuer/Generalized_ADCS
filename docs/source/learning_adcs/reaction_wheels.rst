Reaction Wheel
==============

.. image:: ../_static/learning_adcs/actuators/reaction_wheel_render.png
   :alt: GenADCS render of the lesson's 3U CubeSat against the stars, with its reaction wheel drawn as a disk on the body.
   :width: 240px
   :align: center

A frame from this lesson's GenADCS animation: the 3U CubeSat with one
reaction wheel along its long axis. The spacecraft model is illustrative.

Accelerating a wheel transfers angular momentum to it and gives the spacecraft
an equal and opposite change. Braking the wheel transfers momentum back. With
no external torque, the total angular momentum is conserved.

GenADCS integrates the coupled body and wheels as

.. math::

   \begin{aligned}
   \left(\mathbf{J} - A_{\mathrm{rw}} D A_{\mathrm{rw}}^{T}\right)
   \dot{\boldsymbol\omega}^{\mathcal B}
   &= \boldsymbol\tau_{\mathrm{ext}}^{\mathcal B}
      + A_{\mathrm{rw}}\mathbf{u}
      - \boldsymbol\omega^{\mathcal B}\times
        \left(\mathbf{J}\boldsymbol\omega^{\mathcal B}
        + A_{\mathrm{rw}}\boldsymbol h\right), \\
   \dot{\boldsymbol h} &= -\mathbf{u}
      - D A_{\mathrm{rw}}^{T}\dot{\boldsymbol\omega}^{\mathcal B}.
   \end{aligned}

Here, :math:`\mathbf{J}` is the spacecraft inertia, rotors included;
:math:`A_{\mathrm{rw}}` has the wheel spin axes as columns;
:math:`D` is the diagonal matrix of rotor inertias;
:math:`\boldsymbol h` is the vector of wheel momenta relative to the body,
one per wheel; and :math:`\mathbf{u}` is the vector of commanded wheel
torques (``commanded_wheel_torque``), the reaction torques the wheels apply
to the body. Each rotor takes the opposite torque, so a negative command
spins its wheel up in the positive direction. The cross product includes
gyroscopic coupling to the wheel momentum. Each wheel's torque and momentum
are limited by its ``max_torque`` and ``max_momentum``.
:doc:`../backends/hardware/actuators` states the model; see also
:doc:`../backends/propagation/attitude_propagators`. Markley and Crassidis
(2014), section 3.3, derive these equations.

A wheel at ``max_momentum`` cannot absorb more momentum in that direction.
A torque command that would push it further has no effect, and the body
coasts at its current rate. The excess momentum must be removed with an
external torque, for example from magnetorquers; see
:doc:`momentum_dumping`. The simulator conserves the total angular momentum
when a wheel saturates: with ``max_momentum`` lowered to
:math:`2\times10^{-4}` N·m·s, so that this example's wheel reaches its limit
at 7 s and stays there for over 20 s, the total stays within
:math:`2\times10^{-19}` N·m·s of zero, under :math:`10^{-13}` % of
``max_momentum``.

The example gives a 4 kg 3U CubeSat a single small wheel along its long
(:math:`z`) axis: rotor inertia :math:`5\times10^{-6}` kg·m², at most
:math:`3\times10^{-5}` N·m of torque. That limit is deliberately low, so the
torque-limited phase shows; common CubeSat wheels give about 1 to a few
mN·m. An attitude controller commands a quarter turn about :math:`z`: the
target :math:`q = (\cos 45°, 0, 0, \sin 45°)` (scalar first) is a −90° turn
in GenADCS's convention, so body :math:`x` ends along inertial
:math:`-y`. Schaub and Junkins, and Markley and Crassidis, would write this
attitude with the conjugate quaternion
:math:`(\cos 45°, 0, 0, -\sin 45°)` (Markley and Crassidis put the scalar
last). The wheel speeds up, which turns the body the other way;
then the controller brakes the wheel, and the body stops at the target. No
disturbance torques are configured.

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/actuators/reaction_wheel.gif" alt="The 3U CubeSat turning a quarter turn about its long axis, driven by its reaction wheel, and coming to rest. The wheel glyph's apparent spin is not to scale; because the real wheel turns faster than the frame rate, the glyph can appear to stand still or spin backward." style="width:80%;">

The animation is not in real time, and the wheel glyph's apparent spin is
not to scale: at up to 12 revolutions per second, the real wheel turns too
fast for the frame rate, so the glyph can appear to stand still or spin
backward (the wagon-wheel effect).

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/actuators/reaction_wheels.py

      # save the figures and 3-D replays, and render the videos
      python GenADCS/examples/learning_adcs/actuators/reaction_wheels.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/actuators/reaction_wheels.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/actuators/reaction_wheels.py
   :start-at: # One wheel on the body z axis
   :end-before: # ---------------------------------------------------------------- numbers

.. admonition:: Choosing a controller
   :class: tutorial-tip

   GenADCS controllers are built in, so they run on every backend. An
   ``AttitudeController`` combines a feedback law (here the feedback-linearized
   MRP law, with gains ``kp`` and ``kd``), a feedforward term, and an allocator
   that turns the requested body torque into wheel commands. Put it in an
   ``ADCSStateMachine`` mode together with a goal, such as a
   ``QuaternionGoal``. See :doc:`../backends/hardware/controllers/index` and
   :doc:`../backends/hardware/goals`.

.. image:: ../_static/learning_adcs/actuators/reaction_wheel_rates.png
   :alt: Three panels. The wheel speed rises to 75 rad/s at 15 s and decays back to zero. The body z rate mirrors it, reaching minus 0.056 rad/s and returning to zero. The commanded torque sits at the minus 3e-5 N m limit for the first 10 s, then turns positive to brake.
   :width: 80%
   :align: center

For the first 10 s the controller asks for more than the wheel can give, so
the command sits at the :math:`-3\times10^{-5}` N·m limit; the negative
torque on the body spins the wheel up in the positive direction. The wheel reaches
its top speed, 718 rpm, at 15 s, when the body turns fastest, at 3.23 °/s.
From then on, the wheel brakes and the body slows. The pointing error is
23.3° at 30 s and 2.1° at 60 s; by 150 s the body is on target and both the
body and the wheel are at rest.

The body's angular momentum about :math:`z` mirrors the wheel's at every
step: their sum stays below :math:`10^{-18}` N·m·s, while the wheel stores
up to :math:`3.8\times10^{-4}` N·m·s. The Python, C++ and Rust backends
give the same results.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   Wheel speed is stored through momentum:
   :math:`\Omega_{\mathrm{wheel}} = h / J_{\mathrm{rw}}`.

   .. code-block:: python

      run = result.satellites["sat_000"]
      speed = run.satellite_wheel_momenta[-1, 0] / wheel.rotational_inertia  # rad/s

   A spacecraft with wheels needs a ``WheelMomentumState`` in its initial
   ``State``, with one momentum per wheel.

.. admonition:: Mission Recommendations
   :class: mission-recommendations

   * A wheel's torque depends only on its spin-axis direction, so wheels can be
     mounted anywhere. Mounting them near the center of mass limits the shift of
     the center of mass and the parallel-axis inertia, and keeps the lever arm of
     rotor-imbalance forces (jitter) short (Markley and Crassidis 2014, section
     3.3.5). GenADCS ignores the wheel position.
   * Choose wheel axes so the wheels can produce torque about the axes perpendicular
     to the boresight (to slew and hold it), plus roll about the boresight if the
     payload needs it. Three non-coplanar wheels give full three-axis control; a
     fourth (for example in a pyramid) gives redundancy.
