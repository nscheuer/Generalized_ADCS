Environmental Torques
=====================

We model four environmental torques: :doc:`drag <drag_torque>`,
:doc:`SRP torque <srp_torque>`,
:doc:`gravity gradient torque <gravity_gradient_torque>`, and
:doc:`residual dipole torque <residual_dipole_torque>`.
Their relative sizes depend on altitude, solar activity and spacecraft
properties.

.. image:: ../_static/learning_adcs/disturbance_torques/romeo_torque_comparison.png
   :alt: Disturbance torque magnitudes against altitude for the ROMEO microsatellite, with dotted lines at ROMEO's perigee and apogee.
   :width: 80%
   :align: center

Adapted from F. Tuttas, *Design and Verification of the Attitude Control for
Orbital Manoeuvre Phases of the Small Satellite ROMEO*, M.Sc. thesis, Institute
of Space Systems, University of Stuttgart, 2021,
`doi:10.13140/RG.2.2.31214.89927
<https://doi.org/10.13140/RG.2.2.31214.89927>`_.
The curves are for ROMEO, a University of Stuttgart IRS microsatellite of
about 60 kg, so their absolute values are not comparable with the 3U results
below; the dotted lines mark ROMEO's perigee and apogee. Read the curve shapes
qualitatively. The figure also includes thrust-vector misalignment, which is
outside these four environmental models. Drag falls off quickly with altitude,
while gravity gradient and the magnetic dipole torque fall off more slowly
(both as :math:`r^{-3}`), and SRP hardly changes.

The script puts all four models on the same 3U CubeSat, with the panels,
2 cm center-of-mass offset, and 0.01 A·m² residual dipole from the earlier
lessons, in a circular, equatorial (:math:`i = 0°`) 500 km orbit. It starts
at rest, with a fixed inertial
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
     - Orbit mean [nN·m]
     - Peak [nN·m]
   * - Residual dipole
     - 175
     - 306
   * - Drag
     - 29.7
     - 71.5
   * - Gravity gradient
     - 26.8
     - 48.9
   * - SRP
     - 1.9
     - 4.6

For this spacecraft at 500 km, the residual dipole dominates, drag and
gravity gradient are about six times smaller, and SRP is about a hundred
times smaller. SRP is zero for the 37% of the orbit spent in Earth's shadow.
The torques change as the spacecraft turns: after one orbit it rotates at
0.25 °/s, and its attitude is 143° away from the torque-free run.

These numbers depend on the orbit and on solar activity. The atmosphere uses
fixed indices, F10.7 = 150 sfu and Ap = 4. Along this orbit, NRLMSISE-00 gives
a mean density about 8 times lower at solar minimum (F10.7 = 70 sfu, Ap = 4)
and about 4 times higher at solar maximum (F10.7 = 250 sfu, Ap = 15), which
would put the orbit-mean drag torque near 120 nN·m, still below the 175 nN·m
of the residual dipole. In a polar or sun-synchronous orbit the field, and
with it the dipole torque, can be about 1.5 times stronger (up to about 50 µT
at 500 km, against 33 µT on the equator), and the eclipse fraction differs.

.. image:: ../_static/learning_adcs/disturbance_torques/environmental_torques.png
   :alt: Drag, SRP, gravity-gradient, and residual-dipole torque magnitudes over one orbit on a log scale; the residual dipole is largest at around 200 nN m and SRP smallest at a few nN m, zero in eclipse.
   :width: 80%
   :align: center

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: With disturbances

      .. raw:: html

         <img class="adcs-video" src="../_static/learning_adcs/disturbance_torques/environmental_with_disturbances.gif" alt="The 3U CubeSat slowly tumbles under four environmental torques over one orbit.">

   .. grid-item-card:: Without disturbances

      .. raw:: html

         <img class="adcs-video" src="../_static/learning_adcs/disturbance_torques/environmental_without_disturbances.gif" alt="The torque-free 3U CubeSat keeps a fixed inertial attitude over one orbit.">

Across altitudes
----------------

To see which torque dominates at other altitudes, use order-of-magnitude
estimates for the same 3U:

.. math::

   \tau_\text{GG} = \tfrac32 n^2 \Delta J, \qquad
   \tau_\text{m} = m B, \qquad
   \tau_\text{D} = \tfrac12 \rho v^2 C_D A\,\delta, \qquad
   \tau_\text{SRP} = P A (1+q)\,\delta,

with :math:`\Delta J = J_x - J_z = 0.0267` kg·m², :math:`m = 0.01` A·m²,
:math:`B` the largest IGRF-14 field strength along an equatorial orbit, a
broadside face :math:`A = 0.03` m², :math:`C_D = 2.2`, moment arm
:math:`\delta = 2` cm, reflectivity :math:`q = \eta_s + \eta_d = 0.6`,
:math:`v` the speed relative to the co-rotating atmosphere, and the drag
torque averaged over the orbit with NRLMSISE-00 at F10.7 = 150 sfu, Ap = 4.
The table is for the epoch 21 November 2025 (JD 2461000.5), the same
``julian_date`` as in ``comparing_disturbance_torques.py``.

.. list-table:: Order-of-magnitude torque estimates for the 3U [nN·m]
   :header-rows: 1

   * - Altitude
     - Gravity gradient
     - Residual dipole
     - Drag
     - SRP
   * - 300 km
     - 54
     - 365
     - 954
     - 4.4
   * - 400 km
     - 51
     - 347
     - 152
     - 4.4
   * - 500 km
     - 49
     - 330
     - 31
     - 4.4
   * - 600 km
     - 47
     - 314
     - 7.2
     - 4.4
   * - 800 km
     - 43
     - 285
     - 0.6
     - 4.4

Gravity gradient and the dipole torque scale as :math:`r^{-3}` and change
little over this range. Drag falls roughly exponentially with altitude, and
SRP does not depend on altitude apart from eclipses. For this spacecraft, drag
dominates below roughly 350 km and the residual dipole above it. At 500 km the
estimates are close to the simulated values above (drag is an orbit mean
here, the others are peaks).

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
   altitude, and inertia also serve mission requirements. For the design
   advice, see NASA SP-8018, `Spacecraft Magnetic Torques
   <https://ntrs.nasa.gov/api/citations/19690020961/downloads/19690020961.pdf>`_,
   and F. L. Markley and J. L. Crassidis, *Fundamentals of Spacecraft Attitude
   Determination and Control*, Springer, 2014, Sec. 3.3.6. For the torque
   models, see Y. Yang, *Spacecraft Modeling, Attitude Determination, and
   Control: Quaternion-Based Approach*, CRC Press, 2019, ISBN 9780429446580,
   Ch. 5 (`NASA NTRS 20240009554
   <https://ntrs.nasa.gov/api/citations/20240009554/downloads/Space%20Attitude%20Development%20Control.pdf>`_).
