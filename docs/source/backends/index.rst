API Reference
=============

You always build a simulation in Python, with ``from GenADCS import ...``, and
choose where it runs with ``simulate(..., backend="Python" | "C" | "Rust")``.
Use the **Python** tab for configuration classes, arguments and units on
all three backends. The **C++** and **Rust** tabs show selected native
interfaces and Python bindings. Generated entries can be empty when the
documentation build has no compiled extension to import. Switching tabs
changes the documentation view. The simulation backend is set by
``simulate()``.

This page groups the reference by task. For a guided tour of how the pieces
fit together, start with :doc:`/learning_genadcs/index`. To select outputs
or look up field units and coordinate frames, see :doc:`shared/simulationresult`.

Run a simulation
----------------

Follow the :doc:`source map for all three backends </start_here>` from
configuration through propagation and control to the result.

See :doc:`limitations` for custom Python callbacks, supported controller
stages and restrictions on force models and solvers.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Solvers
      :link: solver/index
      :link-type: doc

      ``Solver`` and ``CoupledSolver``: the end time, and which propagator
      advances the orbit and attitude.

   .. grid-item-card:: Propagators
      :link: propagation/index
      :link-type: doc

      Coupled RK4 and DOP853, Keplerian orbits, RK4 and reference attitude,
      and the closed control loop they all run.

   .. grid-item-card:: State
      :link: state/index
      :link-type: doc

      ``State``: attitude, orbit and internal states such as wheel momentum.

   .. grid-item-card:: Configuration
      :link: config/index
      :link-type: doc

      ``DynamicsConfig``, which picks the force and torque models, and
      ``SimulationConfig``.

Model the spacecraft
--------------------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Satellite and geometry
      :link: hardware/satellite
      :link-type: doc

      ``Satellite``, ``SatelliteGeometry`` and panels: mass, inertia and the
      outer surfaces used by drag and solar pressure.

   .. grid-item-card:: Sensors and actuators
      :link: hardware/sensors
      :link-type: doc

      Gyroscopes, magnetometers, Sun and Earth sensors, star trackers and
      GNSS. Reaction wheels and magnetorquers are on the actuators page.

   .. grid-item-card:: Estimators
      :link: hardware/estimator
      :link-type: doc

      EKF, MEKF and UKF attitude filters, and augmented filters that also
      estimate bias, inertia, residual dipole or torque.

   .. grid-item-card:: Controllers and goals
      :link: hardware/controllers/index
      :link-type: doc

      B-dot, magnetic pointing, wheel control and momentum management.
      Pointing goals are on the goals page.

   .. grid-item-card:: Mission logic
      :link: hardware/state_machine
      :link-type: doc

      OBC and ADCS state machines, modes, transitions, telecommands and FDIR.

   .. grid-item-card:: All hardware
      :link: hardware/index
      :link-type: doc

      Every hardware page: the satellite, its subsystems, actuators, goals
      and more.

Model the environment and errors
--------------------------------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Forces and torques
      :link: dynamics/index
      :link-type: doc

      Zonal gravity, drag, solar radiation pressure, third-body,
      gravity-gradient and residual-dipole models.

   .. grid-item-card:: Environment
      :link: environment/index
      :link-type: doc

      The central body, zonal gravity, atmosphere and space weather,
      magnetic field, ephemeris and star catalogue that ``Environment``
      holds.

   .. grid-item-card:: Noise
      :link: noise/index
      :link-type: doc

      The ``Noise`` and ``GaussianWhiteNoise`` classes that the constant-torque
      and body-fixed force models use. Sensors take a covariance
      matrix or, for ``CoarseSunSensor``, a scalar ``noise_variance``.
      The uniform, quantization, Gauss–Markov and flicker classes are not
      applied by any model yet.

   .. grid-item-card:: Bias
      :link: bias/index
      :link-type: doc

      Fixed, linear-drift, random-walk and scale-factor biases.

   .. grid-item-card:: Helpers
      :link: helpers/index
      :link-type: doc

      Rotations and frames, time scales, random numbers, and saving and
      loading results.

   .. grid-item-card:: Shared
      :link: shared/index
      :link-type: doc

      ``SimulationResult``, ``ResultsFormat``, composable ``plot()`` and
      ``Subplot`` classes, the 3-D viewer, and configuration validation.

The whole configuration API
---------------------------

.. dropdown:: Show the class diagram
   :icon: project

   Every configuration class and how they connect. Click the diagram to open
   it full size.

   .. image:: /_static/diagrams/simulation_configuration-light.svg
      :class: only-light
      :target: ../_static/diagrams/simulation_configuration-light.svg
      :alt: Class diagram of the full GenADCS configuration API.

   .. image:: /_static/diagrams/simulation_configuration-dark.svg
      :class: only-dark
      :target: ../_static/diagrams/simulation_configuration-dark.svg
      :alt: Class diagram of the full GenADCS configuration API.

.. toctree::
   :hidden:

   limitations
   state/index
   config/index
   hardware/index
   dynamics/index
   environment/index
   noise/index
   bias/index
   propagation/index
   solver/index
   helpers/index
   shared/index

.. Auto-discovered API pages

.. toctree::
   :hidden:

   python_reference/simulate
   python_reference/simulate_constellation

.. End auto-discovered API pages
