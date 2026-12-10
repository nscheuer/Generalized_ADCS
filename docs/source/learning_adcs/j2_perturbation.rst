J2 Perturbation
===============

Earth is slightly wider at the equator than at the poles. Its gravity therefore
differs from the gravity of a perfect sphere. The largest correction is called
:math:`J_2`; it slowly turns the orbital plane of an inclined spacecraft.

This example starts at about 500 km altitude, on a 428 × 500 km orbit
inclined 49.8° (the initial speed is a little below circular, so it starts at
apogee), and propagates the same orbit for two days with three gravity models: two-body
gravity only (J0), two-body plus J2, and two-body plus J2 through J6.
Adding degrees adds *terms* to Earth's gravity model; it does not multiply the
J2 coefficient.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/orbital_perturbations/j2_perturbation.py

      # save the figures
      python GenADCS/examples/learning_adcs/orbital_perturbations/j2_perturbation.py --save out

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/orbital_perturbations/j2_perturbation.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/orbital_perturbations/j2_perturbation.py
   :start-at: geometry = SatelliteGeometry(
   :end-before: def node_and_inclination(

.. admonition:: Set the gravity model
   :class: tutorial-tip

   Gravity is a force model in the ``DynamicsConfig``. ``ZonalForceModel``
   always includes central gravity; ``degrees`` picks the zonal terms to add.
   ``degrees=()`` gives two-body gravity, ``(2,)`` adds J2, and
   ``(2, 3, 4, 5, 6)`` (the default) adds J2 through J6:

   .. code-block:: python

      from GenADCS.backends.python.dynamics import ZonalForceModel

      dynamics = DynamicsConfig(
          forces=[ZonalForceModel(geometry, environment, degrees=(2,))],
          torques=[],
      )

   See :doc:`../backends/dynamics/zonal_model`. Force models act only with a
   coupled solver, such as ``CoupledSolver``; the ``KeplerianOrbitalPropagator``
   always flies a two-body orbit.

   The zonal gravity model (and the co-rotating atmosphere in the next lesson)
   uses GCRF :math:`+Z` as Earth's spin axis, 0.144° from the true pole. That is
   negligible for these two-day runs.

The orbit plot looks down on the orbits from above the North Pole, in the
Earth-centered inertial frame. Over two days, the two-body orbit retraces the
same ellipse: the inclined orbit seen projected onto the equatorial plane,
squashed by :math:`\cos i \approx 0.645`. With J2, the orbital plane turns,
and the path smears into a band; adding J3 through J6 makes almost no visible difference.

.. image:: ../_static/learning_adcs/orbital_perturbations/j2_orbits.png
   :alt: Three views from above the North Pole. The two-body orbit is a single thin ellipse; the J2 and J2-through-J6 orbits are wider bands because the orbital plane turns over two days.
   :width: 100%
   :align: center

Ascending node and inclination
------------------------------

The script computes the right ascension of the ascending node (RAAN)
:math:`\Omega` and the inclination :math:`i` from the angular momentum
:math:`\mathbf{h} = \mathbf{r}\times\mathbf{v}` at every sample. For J2, the
averaged theory [1]_ gives the node rate

.. math::

   \dot{\Omega} = -\frac{3}{2}\, n\, J_2 \left(\frac{R_E}{p}\right)^2 \cos i,

where :math:`n` is the mean motion, :math:`R_E` is Earth's equatorial radius,
and :math:`p = a(1-e^2)`. For this orbit (:math:`a = 6842.2` km,
:math:`e = 0.0052`), that is :math:`-5.03` °/day.

The simulation gives −5.050 °/day (table below). The formula needs *mean*
elements, but the script feeds it the osculating ones at the start. There, at
the node, the short-period J2 term raises :math:`a` by about 5.6 km; the mean
values :math:`a \approx 6836.6` km and :math:`i \approx 49.788°` give
−5.046 °/day. The remaining 0.1% is second order in :math:`J_2`.

.. image:: ../_static/learning_adcs/orbital_perturbations/j2_elements.png
   :alt: Top, the change in ascending node. The two-body line stays at zero; the J2 and J2-through-J6 lines fall together to about minus 10 degrees after two days, on top of the dashed theory line. Bottom, the two-body inclination is constant, while with J2 it oscillates by 0.04 degrees twice per orbit.
   :width: 80%
   :align: center

.. list-table:: Results after two days (all three backends agree)
   :header-rows: 1

   * - Gravity model
     - Node drift
     - Change in node
     - Inclination
   * - Two-body (J0)
     - 0
     - 0
     - 49.808° (constant)
   * - J2
     - −5.050 °/day
     - −10.100°
     - 49.768° to 49.808°
   * - J2 through J6
     - −5.048 °/day
     - −10.096°
     - 49.768° to 49.808°

The J2 orbit ends 2076 km away from the two-body orbit. Adding J3 through J6
moves the final position by only 1.4 km more.

.. admonition:: Effect on Keplerian elements
   :class: tutorial-tip

   For an inclined orbit, J2 causes the ascending node :math:`\Omega` and
   argument of perigee :math:`\omega` to drift over time [1]_ [2]_:

   .. math::

      \dot{\omega} = \frac{3}{4}\, n\, J_2 \left(\frac{R_E}{p}\right)^2 (5\cos^2 i - 1),
      \qquad
      \Delta\dot{M} = \frac{3}{4}\, n\, J_2 \left(\frac{R_E}{p}\right)^2
                      \sqrt{1-e^2}\,(3\cos^2 i - 1),

   about +4.22 °/day and +0.97 °/day for this orbit; :math:`\Delta\dot{M}` is
   the change in the mean-anomaly rate. At the critical inclinations 63.4° and
   116.6°, :math:`\dot\omega = 0`. Choosing :math:`i` so that
   :math:`\dot\Omega = +0.9856` °/day (about 97.3° at this :math:`a`) makes
   the plane follow the Sun: a sun-synchronous orbit, whose Sun angle
   (beta angle) changes only slowly over the year.

   The mean :math:`a`, :math:`e`, and :math:`i` have no first-order secular
   change; in a propagated orbit they show small periodic variations, like the
   0.04° twice-per-orbit wobble in inclination above.

.. [1] D. A. Vallado, *Fundamentals of Astrodynamics and Applications*,
   4th ed., Microcosm Press, 2013, Sec. 9.6.

.. [2] H. D. Curtis, *Orbital Mechanics for Engineering Students*, 3rd ed.,
   Butterworth-Heinemann, 2014, Sec. 4.7.
