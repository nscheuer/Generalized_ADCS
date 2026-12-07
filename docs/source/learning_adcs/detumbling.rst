Detumbling
==========

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/first_mission/detumbling.gif" alt="A tumbling 3U CubeSat above Earth slowing down under B-dot magnetorquer control." style="width:80%;">

Deployment can leave the spacecraft with an uncertain angular rate. This
example draws eight random post-deployment states and runs the same B-dot
controller on each, using a magnetometer and three magnetorquers. Compare
the spread of the runs and their final rates with your limit for entering
the pointing phase.

The spacecraft is the 4 kg 3U CubeSat from :doc:`magnetorquers`, with three
0.2 A·m² magnetorquers (one per body axis), a magnetometer, and B-dot with
:math:`K = 5\times10^{4}` A·m²·s/T running once per second in the IGRF-14
field; see
``Magnetorquer`` in :doc:`../backends/hardware/actuators`, ``Magnetometer``
in :doc:`../backends/hardware/sensors`, and ``BDot`` in
:doc:`../backends/hardware/controllers/index`. Each run uses its own seed,
``numpy.random.default_rng(seed)``, to draw:

* a random attitude (a normalized random quaternion),
* a spin of 1 to 5 °/s about a random axis,
* a random right ascension of the ascending node and argument of latitude
  on a circular 51.6° orbit (the ISS's inclination) with a 7000 km radius
  (about 620 km altitude).

The tip-off range is illustrative. The NanoRacks CubeSat Deployer interface
document (NR-NRCSD-S0003, section 4.1.6) allows up to 5 °/s per axis, about
8.7 °/s in total. B-dot runs continuously, and the model assumes the
magnetorquers do not disturb the magnetometer (see :doc:`magnetorquers`).

Each run lasts 6000 s, about one orbit. The same seed also sets the
magnetometer noise through ``simulate(..., seed=seed)``. The animation shows
the first run.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/first_mission/detumbling.py

      # save the figure and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/first_mission/detumbling.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/first_mission/detumbling.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/first_mission/detumbling.py
   :start-at: def random_initial_state
   :end-before: # ---------------------------------------------------------------- numbers

.. image:: ../_static/learning_adcs/first_mission/detumbling_mc.png
   :alt: Top, the x, y and z body rates of eight runs start between about -0.06 and 0.06 rad/s and shrink toward zero over 6000 s, one run more slowly than the rest. Bottom, the angular speed of each run on a log scale falls from 1 to 4 degrees per second to between 0.06 and 0.3 degrees per second, crossing a dashed 0.5 degree per second line between about 12 and 89 minutes.
   :width: 80%
   :align: center

The runs start between 1.22 °/s and 4.25 °/s (median 2.82 °/s). After 15
minutes they span 0.41 to 2.45 °/s, after 30 minutes 0.20 to 1.66 °/s
(median 0.46 °/s), and after one hour 0.03 to 0.82 °/s (median 0.20 °/s).
At the end of the 6000 s window every run is between 0.061 °/s and
0.316 °/s.

Suppose the pointing phase may start once the spacecraft stays below
0.5 °/s. The quickest run gets there after 12.0 minutes, and six of the eight
runs by 31 minutes. One run (seed 4) needs 88.7 minutes, almost a full orbit.
The final rates do not reach zero: as in :doc:`magnetorquers`, B-dot slows
the spacecraft until it turns roughly with the field, but cannot bring it
fully to rest.

How quickly a run detumbles depends on its spin axis and orbit, not only on
its starting speed. Seed 4 starts at 3.43 °/s, slower than seed 0
(4.25 °/s, below the limit after 27.2 minutes), but takes more than three
times as long. Size the detumbling phase from the slowest runs of a Monte
Carlo set, not from a single nominal case.

The Python, C++ and Rust backends give the same numbers, except for a few
final rates that differ in the third digit (0.062 instead of 0.061 °/s on
C++).

.. admonition:: Tips and tricks
   :class: tutorial-tip

   There is no Monte Carlo helper: loop over seeds, draw each run's initial
   state from ``numpy.random.default_rng(seed)``, and pass the same seed to
   ``simulate`` for the sensor noise. A list of results plots every run in
   one figure:

   .. code-block:: python

      results = []
      for seed in range(8):
          rng = np.random.default_rng(seed)
          results.append(simulate(satellite, environment, dynamics,
                                  random_initial_state(rng), solver, seed=seed))

      plot(results, BodyAngularRatePlot(), mode="spaghetti")

   ``mode="1sigma"`` and ``mode="10-90"`` draw a mean or median line with a
   shaded band instead.

Next: :doc:`Pointing <mission_pointing>`.
