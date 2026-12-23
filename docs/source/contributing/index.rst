Contributing
============

Thank you for your interest in contributing to **Generalized ADCS**!

This project is a research-grade simulation framework for spacecraft attitude
determination and control (ADCS). We welcome contributions from students,
researchers and industry engineers with interests in spacecraft dynamics,
estimation and control.

Ways to contribute
------------------

- Develop new :doc:`controllers <adding_a_controller>`,
  :doc:`pointing goals <adding_a_goal>` or allocators.
- Add :doc:`sensor <adding_a_sensor>`, actuator, noise or bias models.
- Implement new :doc:`estimators <adding_an_estimator>`.
- Add :doc:`force and torque <adding_a_force_or_torque>` or
  :doc:`environment <adding_an_environment_model>` models,
  :doc:`output fields <adding_an_output_field>` or
  :doc:`OBC conditions <adding_an_obc_condition>`.
- Create simulation scenarios, examples or benchmark cases.
- Expand test and validation coverage.
- Improve or extend the documentation, including the Learning ADCS lessons.
- Fix bugs and optimize performance.
- Improve the 3-D viewer and plotting tools.

A model added to one backend should eventually exist in all three (Python,
C++ and Rust) with the same behavior. The conformance and differential tests
compare the backends only for the models and cases written into them, so add
your model there. Start with the :doc:`code layout <code_layout>`, which says
where each backend keeps the code for one task, then follow the checklist for
the type you are adding. Each checklist ends with a table of what happens
when a step is forgotten.

Actuator inputs
---------------

When an actuator needs a new dynamics input, define it in the public
constructors and the corresponding record in
``GenADCS/backends/shared/actuator_records.py``. Register new built-in classes
there by their exported names. All three propagation adapters use
``prepare_actuators`` to pack the resolved fields into arrays once at setup.
Keep controller limits, device masks and native equations in sync separately.
Add an independent physical check to ``test_actuator_records.py`` and exercise
each supported combination of source class and simulator.

Development setup
-----------------

Follow the :doc:`installation guide <../installation/index>` to create a
checkout and activate its virtual environment. For all three backends, use
CPython 3.12 and the tools in :doc:`../local_build`. From the checkout root,
install the pinned dependencies and editable package, then compile the
extensions in that same environment.

.. code-block:: bash

   just -f build.python.just build
   just -f build.cpp.just build
   just -f build.rust.just build

See :doc:`dependencies` for locked installs and version checks. To work on
the documentation, also run ``python -m pip install -r docs/requirements.txt``.

Tests
-----

The tests live in ``GenADCS/tests/``: unit tests per backend, plus conformance
and differential tests that compare the backends with each other. Run the suite
for each backend you changed. The conformance and differential tests are pytest
tests, so only the Python recipe runs them, and they need the C++ and Rust
extensions built. The C++ and Rust recipes run that backend's own unit tests.

.. code-block:: bash

   just -f build.python.just test
   just -f build.cpp.just test
   just -f build.rust.just test

The Python recipe disables JIT compilation. After editing a shared Numba
helper, also exercise its compiled callers in a fresh cache. A cached caller
can retain the previous version of a helper imported from another module.
For example, run the compiled simulation checks from the repository root
in a POSIX shell.

.. code-block:: bash

   NUMBA_DISABLE_JIT=0 NUMBA_CACHE_DIR="$(mktemp -d)" python -m pytest GenADCS/tests/backends/python/propagation/test_compiled_simulate.py

Before opening a pull request
-----------------------------

- Run the :doc:`formatting and lint checks <quality>` on your changes.
- Add or update tests for new behavior.
- Make sure all existing tests pass.
- Avoid significant performance regressions; the
  :doc:`benchmarks <../benchmarks/index>` can be rerun locally.
- Make sure the documentation builds without warnings (see
  :doc:`../local_build`), and document new models as described in
  :doc:`documentation`.
- Cite the sources of new algorithms on the :doc:`citations` page.

Questions and ideas go to
`Discussions <https://github.com/nscheuer/Generalized_ADCS/discussions>`__, and
bugs to `Issues <https://github.com/nscheuer/Generalized_ADCS/issues>`__.

.. toctree::
   :hidden:

   documentation
   quality
   code_layout
   adding_a_sensor
   adding_a_goal
   adding_a_controller
   adding_an_estimator
   adding_a_force_or_torque
   adding_an_environment_model
   adding_an_output_field
   adding_an_obc_condition
   dependencies
