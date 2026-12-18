.. meta::
   :description: GenADCS (Generalized ADCS) is an open-source spacecraft attitude
      determination and control simulator for research, education and flight
      software development, with Python, C++ and Rust backends.

.. rst-class:: adcs-home

Generalized ADCS
================

.. rst-class:: adcs-home-version

Version |release|

.. raw:: html

   <img class="adcs-video adcs-hero" src="_static/home/hero.gif"
        alt="The GenADCS 3-D viewer: a spacecraft above Earth turns on its reaction wheels and starts Sun pointing, with its sensors' fields of view drawn around it and the mission timeline running along the bottom."
        style="width:100%;">

**GenADCS** is an open-source simulator for spacecraft attitude determination
and control (ADCS). It models the spacecraft, its orbit and environment, its
sensors and actuators, and the estimators, controllers and mission logic that
run on board. You build a simulation once in Python and run it on a Python,
C++ or Rust backend. It is made for research, teaching and flight-software
development.

.. raw:: html

   <div id="adcs-home-version-selector"></div>

.. container:: adcs-buttons

   .. button-ref:: installation/index
      :ref-type: doc
      :color: primary
      :class: sd-mr-2

      Get started

   .. button-link:: https://github.com/nscheuer/Generalized_ADCS
      :color: secondary
      :outline:

      :octicon:`mark-github` GitHub

Start here
----------

Trace a run in :doc:`start_here` or look up :doc:`CONVENTIONS`.

.. grid:: 1 2 2 4
   :gutter: 3

   .. grid-item-card:: :octicon:`download;1.3em` Installation
      :link: installation/index
      :link-type: doc

      Install the Python package with pip on Linux, Windows or macOS.

   .. grid-item-card:: :octicon:`stack;1.3em` Learning GenADCS
      :link: learning_genadcs/index
      :link-type: doc

      How the package fits together, with diagrams and runnable examples.

   .. grid-item-card:: :octicon:`mortar-board;1.3em` Learning ADCS
      :link: learning_adcs/index
      :link-type: doc

      A course in spacecraft attitude determination and control.

   .. grid-item-card:: :octicon:`code;1.3em` API Reference
      :link: backends/index
      :link-type: doc

      Every component, with Python, C++ and Rust tabs.

What you can do with Generalized ADCS
-------------------------------------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Run one model on three backends

      Configure a spacecraft once and run it on the Python (Numba), C++ or
      Rust backend by changing one argument to ``simulate()``.

      :doc:`Learning GenADCS <learning_genadcs/index>` ·
      `Example <https://github.com/nscheuer/Generalized_ADCS/blob/main/GenADCS/examples/benchmarks/single_import_backend_switch.py>`__

   .. grid-item-card:: Model sensors and actuators

      Model gyroscopes, magnetometers, accelerometers, star trackers, coarse
      and fine Sun sensors, Earth sensors, GNSS, reaction wheels and
      magnetorquers. Set Gaussian sensor noise with a covariance matrix or,
      for ``CoarseSunSensor``, a scalar ``noise_variance``. Augmented attitude
      filters can estimate biases for gyroscopes, magnetometers, coarse and
      fine Sun sensors and fine Earth sensors with ``estimate_bias=True``.

      :doc:`Hardware API <backends/hardware/index>` ·
      `Example <https://github.com/nscheuer/Generalized_ADCS/blob/main/GenADCS/examples/plotting/sensors/flagship_leo_all_sensors.py>`__ ·
      :doc:`Lesson <learning_adcs/attitude_sensors>`

   .. grid-item-card:: Simulate the space environment

      IGRF-14, WMM and CHAOS-8 magnetic fields, NRLMSISE-00 atmosphere
      (fixed or recorded space-weather indices) and tabulated SMAD atmosphere,
      DE421 ephemeris, J2–J6 gravity, and drag, solar radiation pressure,
      gravity gradient, residual dipole and lunisolar perturbations.

      :doc:`Environment API <backends/environment/index>` ·
      :doc:`Dynamics API <backends/dynamics/index>` ·
      `Example <https://github.com/nscheuer/Generalized_ADCS/blob/main/GenADCS/examples/plotting/ephemeris/srp_torque.py>`__ ·
      :doc:`Lesson <learning_adcs/disturbance_torques>`

   .. grid-item-card:: Design attitude controllers

      B-dot and B-cross detumbling, Lovera, Wisniewski, WisniewskiPD and MagSpin
      magnetic control, and a modular controller built from MRP feedback,
      L2 or L∞ allocation and Hogan–Schaub momentum desaturation.

      :doc:`Controllers API <backends/hardware/controllers/index>` ·
      `Example <https://github.com/nscheuer/Generalized_ADCS/blob/main/GenADCS/examples/hardware/ADCS_subsystem/controllers/example_4rw_linf_desat.py>`__ ·
      :doc:`Lesson <learning_adcs/attitude_control>`

   .. grid-item-card:: Estimate attitude

      EKF, MEKF, sequential UKF, sequential square-root UKF and batched UKF,
      with augmented variants that also estimate sensor bias, residual
      dipole, external torque or inertia.

      :doc:`Estimator API <backends/hardware/estimator>` ·
      `Example <https://github.com/nscheuer/Generalized_ADCS/blob/main/GenADCS/examples/hardware/ADCS_subsystem/estimator/example_augmented_mekf_sensor_bias.py>`__ ·
      :doc:`Lesson <learning_adcs/attitude_estimation>`

   .. grid-item-card:: Run a mission

      On-board-computer and ADCS state machines with mode timelines,
      telecommands and FDIR monitors, from deployment and detumbling to
      pointing.

      :doc:`State machine API <backends/hardware/state_machine>` ·
      `Example <https://github.com/nscheuer/Generalized_ADCS/blob/main/GenADCS/examples/hardware/OBC_subsystem/example_obc_state_machine.py>`__ ·
      :doc:`Lesson <learning_adcs/first_mission>`

   .. grid-item-card:: Visualize the results

      Plot attitude, rates, sensors, environment, torques, wheel momentum,
      estimator diagnostics and modes, or replay a run in the 3-D Godot
      viewer and render it to video.

      :doc:`Plotting API <backends/shared/plotting>` ·
      :doc:`Viewer API <backends/shared/viewer>` ·
      `Example <https://github.com/nscheuer/Generalized_ADCS/blob/main/GenADCS/examples/hardware/OBC_subsystem/example_obc_godot.py>`__ ·
      :doc:`Plotting <learning_genadcs/plotting_results>` ·
      :doc:`Viewer <learning_genadcs/viewer>`

   .. grid-item-card:: Add your own models

      On the Python backend, use
      :doc:`CustomController.from_python <backends/hardware/controllers/custom>`
      for a control law or
      :doc:`CustomEstimator.from_python <backends/hardware/custom_estimator>`
      for an attitude update. Both call regular Python while propagation
      stays compiled with Numba enabled. To add a goal or sensor, implement
      it in each backend that will run it.

      :doc:`Contributing <contributing/index>` ·
      `Tests <https://github.com/nscheuer/Generalized_ADCS/tree/main/GenADCS/tests>`__

Research
--------

Generalized ADCS is based on the PhD research of Patrick McKeen and is
described in papers at SmallSat Europe 2026 and the 40th Annual Small Satellite
Conference. See :doc:`papers/index` for the papers, posters and BibTeX, and
:doc:`contributing/citations` for the sources behind the package's algorithms
and models.

.. grid:: 2
   :gutter: 3

   .. grid-item::

      .. image:: _static/starlab_logo.svg
         :alt: MIT STARLab logo
         :height: 80px
         :class: adcs-logo
         :target: https://aeroastro.mit.edu/starlab/

   .. grid-item::

      .. image:: _static/ssc_logo.png
         :alt: MIT Small Satellite Collaborative logo
         :height: 80px
         :class: adcs-logo
         :target: https://aeroastro.mit.edu/small-satellite-collaborative/

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Get Started

   installation/index
   local_build
   start_here
   CONVENTIONS
   learning_genadcs/index
   learning_adcs/index

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Reference

   backends/index
   satellite_factory
   contributing/citations
   benchmarks/index

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Project

   release_notes/index
   papers/index
   contributing/index
   contributing/about
