Installation
============

Generalized ADCS 0.3.0 builds from source and needs Python 3.10 or newer.

Python backend
--------------

.. code-block:: bash

   git clone https://github.com/nscheuer/Generalized_ADCS.git
   cd Generalized_ADCS
   python3 -m venv venv && source venv/bin/activate
   python -m pip install -r requirements.txt
   python -m pip install --no-deps -e .

C++ and Rust backends (optional)
--------------------------------

Both build with `just <https://github.com/casey/just>`__ recipes from the same
activated environment. CMake and pybind11 come from ``requirements.txt``.

.. code-block:: bash

   just -f build.cpp.just build    # needs a C++17 compiler, Ninja, sccache and Eigen
   just -f build.rust.just build   # needs Cargo (rustup) and sccache

Choosing a backend
------------------

Build the simulation with ``from GenADCS import ...``, then pass
``backend="Python"``, ``backend="C"`` or ``backend="Rust"`` to ``simulate()``.
The C++ and Rust backends must be built first.

Tests
-----

.. code-block:: bash

   just -f build.python.just test
   just -f build.cpp.just test
   just -f build.rust.just test

Generalized ADCS 0.2.x
----------------------

The 0.2.x ``ADCS`` package is on PyPI as
`generalized-adcs <https://pypi.org/project/generalized-adcs/>`__. Its
documentation, including its installation guide, is available through the
version selector in the sidebar.
