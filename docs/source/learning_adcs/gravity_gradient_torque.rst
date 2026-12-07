Gravity Gradient Torque
=======================

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Long axis near nadir

      .. raw:: html

         <img class="adcs-video" src="../_static/learning_adcs/disturbance_torques/gravity_gradient_stable.gif" alt="The long axis of the 3U CubeSat rocks gently about the local vertical over one orbit.">

   .. grid-item-card:: Wide axis near nadir

      .. raw:: html

         <img class="adcs-video" src="../_static/learning_adcs/disturbance_torques/gravity_gradient_unstable.gif" alt="The 3U CubeSat starts with its long axis near the flight direction and swings far from it.">

Earth pulls slightly more strongly on the near side of an elongated spacecraft.
That difference creates a torque which can keep the long axis near the local
vertical (nadir or zenith). The two 500 km runs start 10° from equilibrium and
rotate with the orbit. In one, the 3U spacecraft's long axis starts 10° from
nadir. In the other, a wide axis starts 10° from nadir, leaving the long axis
10° from the flight direction. Without damping, the stable case rocks around
nadir instead of settling there.

The body-frame gravity-gradient torque is

.. math::

   \boldsymbol{\tau}_{\mathrm{GG}}^{\mathcal B}
   = \frac{3\mu_{\oplus}}{r^3}\,
     \hat{\mathbf r}^{\mathcal B}\times
     \left(\mathbf J^{\mathcal B}\hat{\mathbf r}^{\mathcal B}\right)
   = 3n^2\,
     \hat{\mathbf r}^{\mathcal B}\times
     \left(\mathbf J^{\mathcal B}\hat{\mathbf r}^{\mathcal B}\right),

where :math:`r` is the distance from Earth's center,
:math:`n = \sqrt{\mu_{\oplus}/r^3}` is the orbital rate of a circular orbit,
and :math:`\hat{\mathbf r}^{\mathcal B}` is the unit vector along the local
vertical, in body coordinates (the sign does not matter) [1]_. It depends only on
the inertia matrix. The panels in the example define the 3U shape in the
replay; they do not enter the torque calculation. See
:doc:`../backends/dynamics/gravity_gradient_model`.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/disturbance_torques/gravity_gradient_torque.py

      # save the figure and 3-D replays, and render the videos
      python GenADCS/examples/learning_adcs/disturbance_torques/gravity_gradient_torque.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/disturbance_torques/gravity_gradient_torque.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/disturbance_torques/gravity_gradient_torque.py
   :start-at: # Gravity-gradient dynamics use only
   :end-before: class LongAxisToVerticalPlot

.. admonition:: Night vision
   :class: tutorial-tip night-vision-tip

   .. image:: ../_static/learning_adcs/disturbance_torques/night_vision.svg
      :alt: Night vision button, shaped like binoculars.
      :class: night-vision-icon

   Open a saved replay in the 3-D viewer and click the binoculars button at
   the top right to keep the spacecraft visible while it passes through
   Earth's shadow.

Angle and torque
----------------

A small custom panel measures the angle between the long axis and the local
vertical, from the recorded attitude and position. In the stable run, the
long axis rocks between 0° and 10° from the vertical, swinging from one side
to the other. It passes the vertical about every 1,850 s, so one full libration
takes about 3,700 s, close to the small-angle pitch value
:math:`2\pi / (n\sqrt{3(J_y - J_z)/J_x}) \approx 3{,}670` s [2]_, with body
:math:`x` along the orbit normal, :math:`y` along-track and :math:`z` toward
nadir. (Here :math:`J_x = J_y`, so writing :math:`J_x - J_z` would give the
same number, but not in general.) The torque is
16.7 nN m at the start and falls to zero each time the axis passes the
vertical.

In the unstable run, the torque at the start is also 16.7 nN m, but it pushes
the long axis away from the flight direction. The axis swings all the way
through the vertical to 80° on the other side and back, and the torque peaks
at 48.9 nN m on the way.

The rule behind this: pitch (rotation about the orbit normal) is stable when
the along-track moment of inertia is larger than the nadir one,
:math:`J_\text{along-track} > J_\text{nadir}`. Full (Lagrange) stability in
roll, pitch and yaw needs
:math:`J_\text{orbit normal} > J_\text{along-track} > J_\text{nadir}` [2]_.
The "wide axis near nadir" start sits near an unstable equilibrium (long axis
along-track, small inertia along-track), so the body librates through about
±80° around the stable one, long axis vertical. With :math:`J_x = J_y`, this
body lies on the neutral-yaw boundary of that rule.

.. code-block:: python

   labels = ("Long axis near nadir", "Wide axis near nadir")
   fig, _ = plot(list(runs.values()), LongAxisToVerticalPlot(labels), TorqueMagnitudePlot(labels))

.. image:: ../_static/learning_adcs/disturbance_torques/gravity_gradient_torque.png
   :alt: Top, the long axis stays within 10 degrees of the vertical in the stable case and swings between 80 degrees and 0 in the unstable case. Bottom, torque magnitudes up to 17 nN m in the stable case and 49 nN m in the unstable case.
   :width: 80%
   :align: center

.. admonition:: Tips and tricks
   :class: tutorial-tip

   Record the gravity-gradient torque with
   ``ResultsFormat(gravity_gradient_torque=True)``; it is stored in body
   coordinates:

   .. code-block:: python

      run = runs["long_axis_near_nadir"].satellites["sat_000"]
      run.gravity_gradient_torque   # N m, shape (samples, 3)

.. [1] F. L. Markley and J. L. Crassidis, *Fundamentals of Spacecraft
   Attitude Determination and Control*, Springer, 2014, Ch. 3.

.. [2] P. C. Hughes, *Spacecraft Attitude Dynamics*, Wiley, 1986 (Dover
   reprint 2004).
