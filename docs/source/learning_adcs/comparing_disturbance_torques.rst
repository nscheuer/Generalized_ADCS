Environmental Torques
=====================

We model four environmental torques: :doc:`drag <drag_torque>`,
:doc:`SRP torque <srp_torque>`,
:doc:`gravity gradient torque <gravity_gradient_torque>`, and
:doc:`residual dipole torque <residual_dipole_torque>`.
Their relative sizes depend on altitude and spacecraft properties.

.. image:: ../_static/learning_adcs/disturbance_torques/romeo_torque_comparison.png
   :alt: Illustrative altitude ranges and torque magnitudes for different disturbance sources.
   :width: 80%
   :align: center

Schematic comparison redrawn from the supplied figure in F. Tuttas,
*Design and Verification of the
Attitude Control for Orbital Manoeuvre Phases of the Small Satellite ROMEO*,
Master's thesis, December 2021, `doi:10.13140/RG.2.2.31214.89927
<https://doi.org/10.13140/RG.2.2.31214.89927>`_. The figure also includes
thrust-vector misalignment, which is outside these four environmental models.
Drag falls off quickly with altitude, while gravity gradient and the
magnetic dipole torque fall off more slowly, and SRP hardly changes.

The script puts all four models on the same 3U CubeSat, with the panels,
2 cm center-of-mass offset, and 0.01 A·m² residual dipole from the earlier
lessons, in a circular 500 km orbit. It starts at rest, with a fixed inertial
attitude, and runs for one orbit (5,677 s). A second run without torques,
from the same start, shows the attitude the spacecraft would have kept.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/disturbance_torques/comparing_disturbance_torques.py

      # save the figure and 3-D replays, and render the videos
      python GenADCS/examples/learning_adcs/disturbance_torques/comparing_disturbance_torques.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/disturbance_torques/comparing_disturbance_torques.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/disturbance_torques/comparing_disturbance_torques.py
   :start-at: geometry = SatelliteGeometry(
   :end-before: TORQUES = {

One orbit at 500 km
-------------------

Each model records its own torque, so one run gives all four. A small custom
panel plots their magnitudes on a log scale:

.. list-table:: Torque magnitudes over one orbit at 500 km
   :header-rows: 1

   * - Torque
     - Orbit mean [nN m]
     - Peak [nN m]
   * - Residual dipole
     - 177
     - 307
   * - Drag
     - 28.5
     - 69.6
   * - Gravity gradient
     - 27.3
     - 48.9
   * - SRP
     - 1.9
     - 4.6

For this spacecraft at 500 km, the residual dipole dominates, drag and
gravity gradient are about six times smaller, and SRP is about a hundred
times smaller. SRP is zero for the 37% of the orbit spent in Earth's shadow.
The torques change as the spacecraft turns: after one orbit it rotates at
0.15 °/s, and its attitude is 155° away from the torque-free run.

.. image:: ../_static/learning_adcs/disturbance_torques/environmental_torques.png
   :alt: Drag, SRP, gravity-gradient, and residual-dipole torque magnitudes over one orbit on a log scale; the residual dipole is largest at around 200 nN m and SRP smallest at a few nN m, zero in eclipse.
   :width: 80%
   :align: center

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: With disturbances

      .. raw:: html

         <video class="adcs-video" autoplay muted loop playsinline
                aria-label="The 3U CubeSat slowly tumbles under four environmental torques over one orbit.">
           <source src="../_static/learning_adcs/disturbance_torques/environmental_with_disturbances.mp4" type="video/mp4">
         </video>

   .. grid-item-card:: Without disturbances

      .. raw:: html

         <video class="adcs-video" autoplay muted loop playsinline
                aria-label="The torque-free 3U CubeSat keeps a fixed inertial attitude over one orbit.">
           <source src="../_static/learning_adcs/disturbance_torques/environmental_without_disturbances.mp4" type="video/mp4">
         </video>

For high-accuracy pointing, a controller can compensate predicted torques with
feedforward, estimate them with an onboard Kalman filter, or combine both.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   Keep the same orbit and initial state when comparing disturbance models,
   and change only the ``DynamicsConfig``:

   .. code-block:: python

      result = simulate(satellite, environment, disturbances, initial, solver)
      quiet = simulate(satellite, environment, DynamicsConfig(), initial, solver)

.. admonition:: Mission Recommendations
   :class: mission-recommendations

   * **Aerodynamic drag:** Place the center of mass near the aerodynamic center
     of pressure; for a symmetric bus, this is often near its geometric center.
     Reduce projected area along the flight direction and avoid unnecessary
     exposed area. A higher orbit reduces atmospheric density and drag torque.

   * **Solar radiation pressure:** Keep the center of mass near the optical
     center of pressure and limit exposed area where the mission permits.
     Less specular reflection can reduce the normal force on a sunlit face;
     check the complete surface model because the net torque also depends on
     illumination and geometry.

   * **Gravity gradient:** Choose a mass distribution with smaller differences
     between principal moments if the aim is to reduce this torque. Aligning a
     principal axis with nadir also reduces the torque at the intended attitude.
     A deliberately elongated spacecraft may instead use gravity gradient for
     passive stabilization.

   * **Residual magnetic dipole:** Minimize current-loop area, route outgoing
     and return currents close together, and control magnetic materials and
     component placement. Some residual moment remains, so measure it and
     include it in the pointing budget.

   These are design directions, not universal optima: projected area, coatings,
   altitude, and inertia also serve mission requirements. See the
   `spacecraft attitude reference hosted by NASA
   <https://ntrs.nasa.gov/api/citations/20240009554/downloads/Space%20Attitude%20Development%20Control.pdf>`_
   (Chapter 5) and NASA SP-8018, `Spacecraft Magnetic Torques
   <https://ntrs.nasa.gov/api/citations/19690020961/downloads/19690020961.pdf>`_.
