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

The downloads show the code for this documentation version. To run an
example, use the matching script under ``GenADCS/examples/`` in a source
checkout and run it from the repository root. This preserves the paths
the script uses to import GenADCS. For C++ or Rust, follow the
:doc:`local build instructions <local_build>` first.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Run one model on three backends

      Configure a spacecraft once and run it on the Python (Numba), C++ or
      Rust backend by changing one argument to ``simulate()``.

      :doc:`Learning GenADCS <learning_genadcs/index>` ·
      `Example <https://github.com/nscheuer/Generalized_ADCS/blob/main/GenADCS/examples/benchmarks/single_import_backend_switch.py>`__

   .. grid-item-card:: Model sensors and actuators

      Gyroscopes, magnetometers, accelerometers, star trackers, coarse and
      fine Sun sensors, Earth sensors and GNSS; reaction wheels and
      magnetorquers; zero-mean Gaussian noise set by a covariance matrix on
      each sensor, and bias models on every sensor but the star tracker.

      :doc:`Hardware API <backends/hardware/index>` ·
      :download:`Example <../../GenADCS/examples/plotting/sensors/flagship_leo_all_sensors.py>` ·
      :doc:`Lesson <learning_adcs/attitude_sensors>`

   .. grid-item-card:: Simulate the space environment

      IGRF-14, WMM and CHAOS-8 magnetic fields, NRLMSISE-00 atmosphere
      (fixed or recorded space-weather indices) and tabulated SMAD atmosphere,
      DE421 ephemeris, J2–J6 gravity, and drag, solar radiation pressure,
      gravity gradient, residual dipole and lunisolar perturbations.

      :doc:`Dynamics API <backends/dynamics/index>` ·
      :download:`Example <../../GenADCS/examples/plotting/ephemeris/srp_torque.py>` ·
      :doc:`Lesson <learning_adcs/disturbance_torques>`

   .. grid-item-card:: Design attitude controllers

      B-dot and B-cross detumbling, Lovera, Wisniewski and MagSpin
      magnetic control, and a modular controller built from MRP feedback,
      L2 or L∞ allocation and Hogan–Schaub momentum desaturation.

      :doc:`Controllers API <backends/hardware/controllers/index>` ·
      :download:`Example <../../GenADCS/examples/hardware/ADCS_subsystem/controllers/example_4rw_linf_desat.py>` ·
      :doc:`Lesson <learning_adcs/attitude_control>`

   .. grid-item-card:: Estimate attitude

      EKF, MEKF, sequential UKF, sequential square-root UKF and batched UKF,
      with augmented variants that also estimate sensor bias, residual
      dipole, external torque or inertia.

      :doc:`Estimator API <backends/hardware/estimator>` ·
      :download:`Example <../../GenADCS/examples/hardware/ADCS_subsystem/estimator/example_augmented_mekf_sensor_bias.py>` ·
      :doc:`Lesson <learning_adcs/attitude_estimation>`

   .. grid-item-card:: Run a mission

      On-board-computer and ADCS state machines with mode timelines,
      telecommands and FDIR monitors, from deployment and detumbling to
      pointing.

      :doc:`State machine API <backends/hardware/state_machine>` ·
      :download:`Example <../../GenADCS/examples/hardware/OBC_subsystem/example_obc_state_machine.py>` ·
      :doc:`Lesson <learning_adcs/first_mission>`

   .. grid-item-card:: Visualize the results

      Plot attitude, rates, sensors, environment, torques, wheel momentum,
      estimator diagnostics and modes, or replay a run in the 3-D Godot
      viewer and render it to video.

      :doc:`Helpers API <backends/helpers/index>` ·
      :download:`Example <../../GenADCS/examples/hardware/OBC_subsystem/example_obc_godot.py>` ·
      :doc:`Plotting <learning_genadcs/plotting_results>` ·
      :doc:`Viewer <learning_genadcs/viewer>`

   .. grid-item-card:: Add your own models

      Contribute a model by adding it to the Python backend and, to run it on
      C++ and Rust, to each native backend. ``simulate()`` runs only the
      built-in classes: the Python backend rejects a goal, sensor or estimator
      of your own with a ``TypeError``, and a controller of your own goes
      through ``CustomController``. Conformance and differential tests check that the
      C++ and Rust backends match Python.

      :doc:`Contributing <contributing/index>` ·
      `Tests <https://github.com/nscheuer/Generalized_ADCS/tree/fe05cfb2cccb80fcff441a061305dbf9e3303289/GenADCS/tests>`__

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
