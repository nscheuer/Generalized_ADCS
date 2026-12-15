Installation
============

Choose your operating system. These steps install the Python package with pip.
Python 3.10 or newer is required. See :doc:`../local_build` to compile the
C++ and Rust backends. The Rust backend needs Python 3.10 to 3.12.
For test tools and native test builds, follow the
:doc:`contributor setup <../contributing/index>` after activating the environment.

.. tab-set::

   .. tab-item:: Linux
      :sync: linux

      .. code-block:: bash

         git clone https://github.com/nscheuer/Generalized_ADCS.git
         cd Generalized_ADCS
         python3 -m venv .venv
         source .venv/bin/activate
         python -m pip install --upgrade pip
         python -m pip install -e .

   .. tab-item:: Windows
      :sync: windows

      Run these commands in PowerShell with Python 3.10 or newer installed.

      .. code-block:: powershell

         git clone https://github.com/nscheuer/Generalized_ADCS.git
         cd Generalized_ADCS
         py -3 -m venv .venv
         .\.venv\Scripts\Activate.ps1
         python -m pip install --upgrade pip
         python -m pip install -e .

   .. tab-item:: macOS
      :sync: macos

      Use a Python 3.10+ installation rather than the system Python.

      .. code-block:: bash

         git clone https://github.com/nscheuer/Generalized_ADCS.git
         cd Generalized_ADCS
         python3 -m venv .venv
         source .venv/bin/activate
         python -m pip install --upgrade pip
         python -m pip install -e .

Verify the installation in the activated environment:

.. code-block:: python

   import GenADCS

The first simulation on the Python backend compiles its Numba kernels before
it starts, under a progress bar labelled "Compiling Numba kernels". The
compiled code is cached, so this happens once per solver configuration.
Measured on an Apple M5 Pro laptop (Python 3.12, Numba 0.68), the first run of
``GenADCS/examples/quickstart.py`` took 158 s and the second 1 s.

Build a simulation with ``from GenADCS import ...`` and select
``backend="Python"``, ``backend="C"``, or ``backend="Rust"`` when calling
``simulate()``. The latter two require the local build.

The older 0.2.x ``ADCS`` package is on PyPI as
`generalized-adcs <https://pypi.org/project/generalized-adcs/>`__. Its guide
is available through the version selector in the sidebar. To port
0.2.x code, read :doc:`/release_notes/migrating_from_0_2`.
