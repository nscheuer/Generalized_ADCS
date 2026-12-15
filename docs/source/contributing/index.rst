Contributing
============

Thank you for your interest in contributing to **Generalized ADCS**!

This project is a research-grade simulation framework for spacecraft attitude
determination and control (ADCS). We welcome contributions from students,
researchers and industry engineers with interests in spacecraft dynamics,
estimation and control.

Ways to contribute
------------------

- Develop new controllers, pointing goals or allocators.
- Add sensor, actuator, noise or bias models.
- Implement new estimators.
- Create simulation scenarios, examples or benchmark cases.
- Expand test and validation coverage.
- Improve or extend the documentation, including the Learning ADCS lessons.
- Fix bugs and optimize performance.
- Improve the 3-D viewer and plotting tools.

A model added to one backend should eventually exist in all three (Python,
C++ and Rust) with the same behavior. The conformance and differential tests
compare the backends only for the models and cases written into them, so add
your model there.

Development setup
-----------------

Follow the :doc:`installation guide <../installation/index>` to create a
source checkout and activate a virtual environment. Choose Python 3.12 for
the pinned dependencies and Rust bindings.

From the repository root, use Bash and `just <https://github.com/casey/just>`__
to install the pinned environment, including pytest and pytest-xdist, and
build both native backends. Install Ninja, sccache, Eigen, a C++17 compiler
and Cargo first.

.. code-block:: bash

   just -f build.python.just build
   just -f build.cpp.just build
   just -f build.rust.just build

For a Python-only check, install the development extras and run the Python
backend tests.

.. code-block:: bash

   python -m pip install -e '.[dev]'
   NUMBA_DISABLE_JIT=1 python -m pytest GenADCS/tests/backends/python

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
