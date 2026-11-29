Tutorials
=========

These tutorials show how to use Generalized ADCS: configuring a simulation,
scheduling pointing goals, running Monte Carlo campaigns, and using the
optional trajectory planners and remote execution. Pages with an example show
the script they run; the scripts live in ``examples/tutorials/`` in the
repository (see :doc:`../getting_started/examples`).

To learn the ADCS theory itself, from rigid-body dynamics to Kalman filters,
follow the :doc:`Education course <../education/index>`.

New here? Start with :doc:`0_0_welcome`, and make sure you have
:doc:`installed Generalized ADCS <../installation/index>` and tried the
:doc:`../getting_started/quickstart`.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Environment and Geometry
      :link: 2_1_environment_and_geometry
      :link-type: doc

      Choose the environment models and describe the spacecraft's surfaces
      for drag and solar radiation pressure.

   .. grid-item-card:: GoalList
      :link: 4_4_goal_list
      :link-type: doc

      Switch between pointing goals on a mission timeline.

   .. grid-item-card:: Monte Carlo
      :link: 7_0_monte_carlo
      :link-type: doc
      :footer: 5 tutorials

      Repeat a simulation while varying the orbit, initial attitude, or goal.
      The final example checks controller performance across those runs.

   .. grid-item-card:: Advanced Topics
      :link: 9_0_advanced_topics
      :link-type: doc
      :footer: 3 tutorials · some need an optional add-on

      Trajectory planners and running part of a simulation on another
      computer.

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Tutorials

   0_0_welcome
   2_1_environment_and_geometry
   4_4_goal_list
   7_0_monte_carlo
   9_0_advanced_topics
