Euler Equations
===============

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_dynamics/largest_principal_axis.gif" alt="A 3U CubeSat spinning steadily about its largest principal axis in the GenADCS 3-D viewer." style="width:80%;">

For a rigid spacecraft without reaction wheels, take moments about the centre
of mass, with the inertia matrix :math:`\mathbf{J}` constant in the body frame
and :math:`\boldsymbol{\omega} = \boldsymbol{\omega}_{\mathcal{B}/\mathcal{I}}`
the body's angular velocity relative to the inertial frame, expressed in
:math:`\mathcal{B}`. The angular momentum is
:math:`\mathbf{H} = \mathbf{J}\boldsymbol{\omega}`, and its rate of change
seen from the inertial frame is the rate seen in the body plus
:math:`\boldsymbol{\omega} \times \mathbf{H}`:
:math:`\dot{\mathbf{H}}|_{\mathcal{I}} = \dot{\mathbf{H}}|_{\mathcal{B}}
+ \boldsymbol{\omega} \times \mathbf{H} = \boldsymbol{\tau}`. That gives
Euler's rotational equation

.. math::

   \mathbf{J}^{\mathcal{B}}\dot{\boldsymbol{\omega}}^{\mathcal{B}}
   + \boldsymbol{\omega}^{\mathcal{B}} \times
     (\mathbf{J}^{\mathcal{B}}\boldsymbol{\omega}^{\mathcal{B}})
   = \boldsymbol{\tau}^{\mathcal{B}}.

All vectors are expressed in the spacecraft body frame :math:`\mathcal{B}`.
:math:`\mathbf{J}^{\mathcal{B}}` is the inertia matrix,
:math:`\boldsymbol{\omega}^{\mathcal{B}}` is the angular velocity, and
:math:`\boldsymbol{\tau}^{\mathcal{B}}` is the total applied torque. GenADCS
integrates this equation, with reaction-wheel momentum and quaternion
kinematics added, in its attitude and coupled propagators; see
:doc:`../backends/propagation/attitude_propagators`.

The example approximates a uniform 4 kg, 10 × 10 × 30 cm 3U spacecraft, with
principal inertias of :math:`0.0333`, :math:`0.0333`, and :math:`0.00667`
kg·m². It has no actuators, and no torques act on it, so
:math:`\boldsymbol{\tau}^{\mathcal{B}} = \mathbf{0}`.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_dynamics/euler_equations.py

      # save the figures and 3-D replays, and render the videos
      python GenADCS/examples/learning_adcs/attitude_dynamics/euler_equations.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_dynamics/euler_equations.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_dynamics/euler_equations.py
   :start-at: # A uniform 4 kg
   :end-before: for name, rate in

Principal-axis spin
-------------------

For this inertia matrix, :math:`x` and :math:`y` share the largest principal
moment; :math:`z` is the smallest. The script spins the spacecraft at 5 °/s
about each, for one full turn (72 s):

.. code-block:: python

   spin((5.0, 0.0, 0.0))   # largest principal axis
   spin((0.0, 0.0, 5.0))   # smallest principal axis

About a principal axis, the cross-product term
:math:`\boldsymbol{\omega} \times (\mathbf{J}\boldsymbol{\omega})` is zero, so
the rate stays fixed in the body. In both runs the body rate does not change
at all, and after 72 s the quaternion is :math:`-1`: the same attitude as at
the start, one full turn later. In one :math:`360°` turn the quaternion
covers half of its :math:`720°` period (see
:ref:`the quaternion section <learning-adcs-quaternions>` of
:doc:`coordinate_frames`).

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Largest axis, :math:`\boldsymbol{\omega} = (5, 0, 0)` °/s

      .. raw:: html

         <img class="adcs-video" src="../_static/learning_adcs/attitude_dynamics/largest_principal_axis.gif" alt="The CubeSat turning end over end about its long side.">

      .. image:: ../_static/learning_adcs/attitude_dynamics/largest_principal_axis.png
         :alt: qW falls from 1 to -1 and qX goes from 0 to -1 and back to 0 over 72 s, half a quaternion period (720 degrees) in one 360-degree turn; the body rate stays constant at 0.087 rad/s about x.
         :width: 100%

   .. grid-item-card:: Smallest axis, :math:`\boldsymbol{\omega} = (0, 0, 5)` °/s

      .. raw:: html

         <img class="adcs-video" src="../_static/learning_adcs/attitude_dynamics/smallest_principal_axis.gif" alt="The CubeSat rolling about its long axis.">

      .. image:: ../_static/learning_adcs/attitude_dynamics/smallest_principal_axis.png
         :alt: qW falls from 1 to -1 and qZ goes from 0 to -1 and back to 0 over 72 s, half a quaternion period (720 degrees) in one 360-degree turn; the body rate stays constant at 0.087 rad/s about z.
         :width: 100%

Both spins are steady in theory. Whether a spin stays steady when the
spacecraft is nudged off the axis is the subject of the next lesson,
:doc:`dzhanibekov_effect`.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   Every recorded field is an array on the result, one row per sample:

   .. code-block:: python

      run = result.satellites["sat_000"]
      run.times_s             # seconds since the start
      run.satellite_attitude  # quaternions, scalar first
      run.satellite_rate      # body rates, rad/s

   Changing the initial ``orientation`` changes the starting attitude: for
   example ``(2**-0.5, 0.0, -2**-0.5, 0.0)`` starts the spacecraft rotated
   :math:`+90°` about the inertial :math:`y` axis (body :math:`x` along
   inertial :math:`-z`), from
   :math:`\mathbf{q} = (\cos(\theta/2), -\hat{\mathbf{n}}\sin(\theta/2))`
   in :doc:`coordinate_frames`.
