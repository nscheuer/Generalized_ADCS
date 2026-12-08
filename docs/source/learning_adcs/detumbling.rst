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
0.2 A·m² magnetorquers (one per body axis), a magnetometer, and B-dot
(Stickler and Alfriend [#stickler]_) with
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
8.7 °/s in total. Design cases should sample tip-off rates up to the
deployer limit. B-dot runs continuously, and the model assumes the
magnetorquers do not disturb the magnetometer (see :doc:`magnetorquers`).

A rough time constant for the rate decay is
:math:`\tau_c \approx 3J/(2KB^2)`: with :math:`J = 0.0333` kg·m²,
:math:`B \approx 30` μT and :math:`K = 5\times10^{4}`, about 1110 s
(19 minutes). The median run below falls from 2.82 °/s to 1.20 °/s in the
first 15 minutes, an e-folding time of about 18 minutes.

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
   :alt: Top, the x, y and z body rates of eight runs start between about -0.06 and 0.06 rad/s and shrink toward zero over 6000 s, most of the way within about 50 minutes. Bottom, the angular speed of each run on a log scale falls from 1 to 4 degrees per second to between 0.1 and 0.15 degrees per second, crossing a dashed 0.5 degree per second line for the last time between about 12 and 59 minutes.
   :width: 80%
   :align: center

The runs start between 1.22 °/s and 4.25 °/s (median 2.82 °/s). After 15
minutes they span 0.39 to 2.45 °/s, after 30 minutes 0.17 to 1.45 °/s
(median 0.50 °/s), and after one hour 0.10 to 0.47 °/s (median 0.16 °/s).
At the end of the 6000 s window every run is between 0.100 °/s and
0.148 °/s.

Suppose the pointing phase may start once the spacecraft stays below
0.5 °/s. The quickest run gets there after 11.7 minutes, and six of the eight
runs by 32 minutes. The slowest run (seed 2) needs 59.0 minutes.
The final rates do not reach zero: as in :doc:`magnetorquers`, B-dot slows
the spacecraft until it turns roughly with the field, but cannot bring it
fully to rest.

How quickly a run detumbles depends on its spin axis and its place on the
orbit, not only on its starting speed. Seed 2 starts at 3.40 °/s, slower
than seed 0 (4.25 °/s, below the limit after 28.7 minutes), but takes about
twice as long. Size the detumbling phase from the slowest runs of a Monte
Carlo set, not from a single nominal case. Eight runs illustrate the method
but do not bound the tail: by the success-run rule
:math:`n = \ln(1-C)/\ln R`, about 90 runs without a failure show 95 %
reliability at 99 % confidence.

The Python and Rust backends print the same numbers. C++ differs in the
last printed digit for a few runs (for example a final rate of 0.139
instead of 0.140 °/s for seed 0, and a last crossing of 31.7 instead of
31.8 minutes for seed 4).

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

.. [#stickler] A. C. Stickler and K. T. Alfriend, "Elementary Magnetic
   Attitude Control System," *Journal of Spacecraft and Rockets*, 13(5),
   282–287, 1976. `doi:10.2514/3.57089 <https://doi.org/10.2514/3.57089>`__.

Next: :doc:`Pointing <mission_pointing>`.
