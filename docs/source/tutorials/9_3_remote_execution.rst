Remote Execution
================

Remote execution lets one computer propagate the spacecraft simulation while
another computes controller commands. The example keeps the environment and
estimators local and sends controller calls to a remote worker.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository. The ``examples/`` folder
   is not part of the pip package; see :doc:`../getting_started/examples`.

   Start the worker on the remote computer:

   .. code-block:: bash

      python -m examples.remote.run_remote_universal_augmented --component controller

   Then, on the simulation computer, set ``ADCS_REMOTE_HOST`` to the worker's
   reachable address and ``ADCS_REMOTE_PORT`` to its listening port (5000 by
   default), and run:

   .. code-block:: bash

      python examples/tutorials/advanced_topics/remote_execution_godot.py

   For a same-computer trial, the example defaults to ``127.0.0.1:5000``.
   Scripts ending in ``_godot.py`` open the 3-D Godot viewer.

.. image:: ../_static/tutorials/advanced_topics/remote_execution.gif
   :alt: Godot animation illustrating the remote controller example.
   :width: 80%
   :align: center

The GIF was rendered with the same controller and spacecraft in a local run;
run the example to execute its controller on the worker. The plot shows
angular rates, magnetorquer commands, final error, and target tracking.

.. image:: ../_static/tutorials/tutorial_08_plots.png
   :alt: Remote execution simulation results with angular rates, commands, final error, and tracking.
   :width: 90%
   :align: center

.. literalinclude:: ../../../examples/tutorials/advanced_topics/remote_execution_godot.py
   :language: python
   :caption: examples/tutorials/advanced_topics/remote_execution_godot.py
