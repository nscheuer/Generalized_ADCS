Learning ADCS
=============

These lessons teach spacecraft attitude determination and control (ADCS)
through simulation. They follow the order of a typical course: how a rigid
spacecraft rotates, what disturbs it, how it is actuated and controlled, how it
senses its orientation, and how a filter turns noisy measurements into an
attitude estimate. The last unit puts these pieces together in a mission.

The lessons are written for upper-level undergraduate and early graduate
students in aerospace, mechanical or electrical engineering, and for anyone
starting work on a CubeSat ADCS.

Before you start
----------------

You will get the most out of the lessons with:

- **Linear algebra**: vectors, matrices, cross products and rotation matrices.
- **Calculus and ordinary differential equations.**
- **Rigid-body dynamics**: angular momentum and the inertia tensor.
- **Attitude kinematics**: quaternions and modified Rodrigues parameters
  (MRPs). Markley and Crassidis (2014) ch. 2-3 and Schaub and Junkins ch. 3
  cover both; Unit 1 summarises the quaternion convention GenADCS uses.
- **Basic Python**, enough to read a short script and change its parameters.

An introductory controls course helps for Unit 5, and basic probability
(Gaussian random variables) helps for Units 6 and 7. Unit 7 also assumes the
linear Kalman filter (predict and update steps); Markley and Crassidis (2014)
ch. 6 reviews it before extending it to attitude.

How the lessons work
--------------------

Each lesson introduces one idea, gives the governing equation where there is
one, and runs a simulation that shows it: a plot, a 3-D animation, or both. A
**Run it** box gives the command for the lesson's script. The scripts are in
the repository's ``GenADCS/examples/learning_adcs/`` folder, one subfolder per
unit; see :doc:`../installation/index` to set up a source checkout. Every
script takes ``--backend Python|C|Rust``, ``--save DIR`` to keep its
figures, ``--show`` to open them in a window, and ``--video`` (with
``--save``) to render its 3-D replays to GIFs. ``--video`` needs the 3-D viewer
(``python -m GenADCS.backends.shared.viewer install-viewer``) and ffmpeg,
either on your ``PATH`` or from ``pip install imageio-ffmpeg``; the package's
``viewer`` extra installs ``imageio-ffmpeg``. Changing a script's parameters
and running it again is the best way to build intuition.

Work through the units in order: each one assumes the ones before it. To learn
how to *use* the package itself, such as building a satellite, choosing a
backend or setting up state machines, see :doc:`../learning_genadcs/index`.

Course map
----------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: 1 · Attitude Dynamics
      :link: attitude_dynamics
      :link-type: doc
      :footer: 3 lessons

      Coordinate frames, Euler's rotational equation, and the instability of
      rotation about the intermediate axis.

   .. grid-item-card:: 2 · Orbits and Perturbations
      :link: orbital_perturbations
      :link-type: doc
      :footer: 2 lessons

      How Earth's oblateness and atmospheric drag change an orbit over days.

   .. grid-item-card:: 3 · Disturbance Torques
      :link: disturbance_torques
      :link-type: doc
      :footer: 5 lessons

      Drag, solar radiation pressure, gravity gradient and residual magnetic
      dipole torques, and how their sizes compare.

   .. grid-item-card:: 4 · Actuators
      :link: actuators
      :link-type: doc
      :footer: 2 lessons

      Reaction wheels exchange momentum with the body; magnetorquers push
      against Earth's magnetic field.

   .. grid-item-card:: 5 · Attitude Control
      :link: attitude_control
      :link-type: doc
      :footer: 7 lessons

      PD control, pointing goals, magnetorquer-only and underactuated control,
      and reaction-wheel momentum management.

   .. grid-item-card:: 6 · Attitude Sensors
      :link: attitude_sensors
      :link-type: doc
      :footer: 8 lessons

      Noise and bias models, and what gyroscopes, magnetometers, coarse and fine
      Sun sensors, star trackers and GPS each measure.

   .. grid-item-card:: 7 · Attitude Determination and Estimation
      :link: attitude_estimation
      :link-type: doc
      :footer: 8 lessons

      From raw measurements to TRIAD and the multiplicative extended Kalman
      filter, with bias, dipole and disturbance estimation.

   .. grid-item-card:: 8 · A First Mission
      :link: first_mission
      :link-type: doc
      :footer: 3 lessons

      Deployment, detumbling with B-dot, and pointing at a ground target.

Further reading
---------------

These textbooks cover the theory behind the lessons in depth:

- F. L. Markley and J. L. Crassidis, *Fundamentals of Spacecraft Attitude
  Determination and Control*, Springer, 2014.
- J. R. Wertz (ed.), *Spacecraft Attitude Determination and Control*,
  D. Reidel, 1978.
- H. Schaub and J. L. Junkins, *Analytical Mechanics of Space Systems*, 4th
  ed., AIAA, 2018.
- D. A. Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed.,
  Microcosm Press, 2013.

The sources for the specific algorithms and models used in Generalized ADCS
are on the :doc:`../contributing/citations` page.

Credits
-------

The course was written by William Goldman, building on Niclas Scheuer's
0.2.2 tutorials, and derives from the education section of the
``docs/redesign`` branch.

The 3-D animations use these third-party assets:

- Spacecraft models (CubeSat - ICECube, CubeSat - 1 RU Generic, CubeSat
  MiRaTa) from `NASA 3D Resources <https://science.nasa.gov/3d-resources/>`__.
  They are illustrative only and are not models of the simulated spacecraft.
- NASA Earth Observatory, Blue Marble Next Generation (R. Stöckli et al.),
  Black Marble 2016 (NASA/NOAA Suomi NPP VIIRS), and Blue Marble 2002 clouds
  (R. Stöckli, R. Simmon; MODIS).
- NASA Earth Observatory elevation and bathymetry maps, derived from the
  GEBCO_08 grid (GEBCO).
- Stars from D. Hoffleit and W. H. Warren, *The Bright Star Catalogue*, 5th
  revised ed., Yale University Observatory, 1991 (CDS VizieR catalogue V/50).

.. toctree::
   :hidden:
   :numbered:
   :maxdepth: 2

   attitude_dynamics
   orbital_perturbations
   disturbance_torques
   actuators
   attitude_control
   attitude_sensors
   attitude_estimation
   first_mission
