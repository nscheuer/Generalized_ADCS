Benchmarks
==========

Speed and accuracy of the GenADCS 3.0 Python (Numba), C++ and Rust backends
against Generalized ADCS 2.x, `Basilisk <https://github.com/AVSLab/basilisk>`__
and `Orekit <https://www.orekit.org/>`__ on one shared scenario: a torque-free
12 kg spacecraft on a 500 km, 51.6° circular orbit with J2 gravity, integrated
with fixed-step RK4 at dt = 0.25 s for the orbit. GenADCS 2.x uses adaptive
RK45 for attitude. The step rates exclude initial Numba compilation.
Each chart lists the hardware, date and commit of the run.

Speed and accuracy
------------------

.. image:: ../_static/benchmarks/speed-light.svg
   :class: only-light
   :alt: Simulation steps per second for each tool in the attitude-plus-orbit and orbit-only scenarios, and final position error after one orbit.

.. image:: ../_static/benchmarks/speed-dark.svg
   :class: only-dark
   :alt: Simulation steps per second for each tool in the attitude-plus-orbit and orbit-only scenarios, and final position error after one orbit.

Speed-up over 2.x
-----------------

.. image:: ../_static/benchmarks/speedup-light.svg
   :class: only-light
   :alt: Speed-up of each tool over Generalized ADCS 2.x, with the three GenADCS 3.0 backends grouped.

.. image:: ../_static/benchmarks/speedup-dark.svg
   :class: only-dark
   :alt: Speed-up of each tool over Generalized ADCS 2.x, with the three GenADCS 3.0 backends grouped.

Scaling with simulated duration
-------------------------------

.. image:: ../_static/benchmarks/scaling-light.svg
   :class: only-light
   :alt: Wall-clock time against simulated duration on log-log axes for each tool.

.. image:: ../_static/benchmarks/scaling-dark.svg
   :class: only-dark
   :alt: Wall-clock time against simulated duration on log-log axes for each tool.

All results
-----------

Headline numbers are for one full orbit (22,708 steps).

.. note::

   The position errors near 0.2 µm are not a ranking of the tools. The
   reference converges to about 1e-14 m, and the RK4 truncation error of the
   scenario after one orbit is about 6 nm, so the errors in the table are the
   rounding of float64 arithmetic accumulated over the orbit, which all tools
   share.

.. include:: ../_static/benchmarks/table.inc

Method
------

* **Speed:** wall-clock time of the propagation call, including each tool's
  per-step state recording, after an untimed setup and warm-up. Median of at
  least three runs; fast tools repeat until two seconds of samples are
  collected. The charts use the median duration (the mean of the two middle
  durations for even sample counts). Results archived before 3.0 used the
  upper middle duration for even counts instead. The archived sample counts
  vary with the tool and the duration of the run.
* **Repeatability:** the suite ran three times on the same laptop, and the
  charts show the run closest to the median of the three. Between runs, the
  one-orbit rates of the Python backend varied most: 87,000 to 122,000 steps
  per second with attitude and 68,000 to 119,000 in the orbit benchmark. The
  other rates differed by 3% to 30%. Small gaps between tools are within this
  variation.
* **Accuracy:** the reference is classic RK4 in 40-digit decimal arithmetic
  at three step sizes with two Richardson extrapolations, evaluated at the
  epoch of each tool's own final orbit and attitude state. The scenario uses
  EGM2008 gravity constants. Run all tools together before replacing the
  table and charts.
* **Fairness notes:** GenADCS 3.0 and Basilisk always integrate attitude
  together with the orbit, so their orbit-only runs include attitude. Orekit
  has no rigid-body attitude dynamics, so it runs only the orbit scenario.
  Generalized ADCS 2.x integrates attitude with SciPy's adaptive RK45.

The scripts, per-tool settings and instructions for reproducing these numbers
are in `benchmarks/ <https://github.com/nscheuer/Generalized_ADCS/tree/3_0/playground/benchmarks>`__.
