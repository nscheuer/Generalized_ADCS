Installation
============

For releases with native wheels, use a CPython 3.15 virtual environment.

.. code-block:: bash

   python -m pip install GenADCS

The wheel includes all three backends. The initial targets are Linux x86-64
(glibc 2.28+), Windows x86-64 and Apple Silicon on macOS 14+. To require a
prebuilt wheel, add ``--only-binary=GenADCS``. If pip selects the source
archive it needs a C++17 compiler, Rust 1.85+ with Cargo and CPython 3.15.

Editable checkout
-----------------

These steps install the Python backend from a checkout without compiling C++ or Rust.
Python 3.15 is required. See :doc:`../local_build` to compile the
C++ and Rust backends.

h5py 3.16.0 has no cp315 wheel, so pip builds it from the sdist and needs
the HDF5 C library and a C compiler first: ``sudo apt install libhdf5-dev``
on Debian/Ubuntu, ``brew install hdf5`` on macOS, or the HDF5 Windows binary
with ``HDF5_DIR`` set to its root.

.. tab-set::

   .. tab-item:: Linux
      :sync: linux

      .. code-block:: bash

         git clone https://github.com/nscheuer/Generalized_ADCS.git
         cd Generalized_ADCS
         python3 -m venv venv
         source venv/bin/activate
         python -m pip install --upgrade pip
         python -m pip install -e .

   .. tab-item:: Windows
      :sync: windows

      Run these commands in PowerShell with Python 3.15 installed.

      .. code-block:: powershell

         git clone https://github.com/nscheuer/Generalized_ADCS.git
         cd Generalized_ADCS
         py -3 -m venv venv
         .\venv\Scripts\Activate.ps1
         python -m pip install --upgrade pip
         python -m pip install -e .

   .. tab-item:: macOS
      :sync: macos

      Use a Python 3.15 installation rather than the system Python.

      .. code-block:: bash

         git clone https://github.com/nscheuer/Generalized_ADCS.git
         cd Generalized_ADCS
         python3 -m venv venv
         source venv/bin/activate
         python -m pip install --upgrade pip
         python -m pip install -e .

Verify the installation in the activated environment:

.. code-block:: python

   import GenADCS

The first simulation on the Python backend compiles its Numba kernels before
it starts, under a progress bar labelled "Compiling Numba kernels". The
compiled code is cached, so this happens once per solver configuration.
Measured on an Apple M5 Pro laptop (Python 3.12, Numba 0.68), the first run of
``GenADCS/examples/other/quickstart.py`` took 158 s and the second 1 s.

Build a simulation with ``from GenADCS import ...`` and select
``backend="Python"``, ``backend="C"``, or ``backend="Rust"`` when calling
``simulate()``. An editable checkout requires a local
build to use the latter two. For the pinned test environment, follow
:doc:`the contributor setup <../contributing/index>`.

The older 0.2.x ``ADCS`` package is on PyPI as
`generalized-adcs <https://pypi.org/project/generalized-adcs/>`__. Its guide
is available through the version selector in the sidebar. To port
0.2.x code, read :doc:`/release_notes/migrating_from_0_2`.
