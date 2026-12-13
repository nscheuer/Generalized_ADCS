Local Build
===========

Build the three backends and the HTML documentation from a source checkout.
The first native build may take several minutes. Choose your operating system.
Python 3.10 or newer is required. The Rust backend builds on Python 3.10 to
3.12 only: its ``pyo3`` 0.20 bindings refuse newer interpreters, so create the
virtual environment with one of those versions (for example
``python3.12 -m venv .venv``) if you want all three backends.

.. tab-set::

   .. tab-item:: Linux
      :sync: linux

      Install prerequisites and activate the project environment (Debian/Ubuntu):

      .. code-block:: bash

         sudo apt update
         sudo apt install -y build-essential libeigen3-dev curl git python3-venv cmake ninja-build
         curl https://sh.rustup.rs -sSf | sh
         source "$HOME/.cargo/env"
         git clone https://github.com/nscheuer/Generalized_ADCS.git
         cd Generalized_ADCS
         python3 -m venv .venv
         source .venv/bin/activate
         python -m pip install -e '.[docs]' pybind11

      **C++**

      .. code-block:: bash

         cmake -S GenADCS/backends/cpp -B build/genadcs_cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')"
         cmake --build build/genadcs_cpp --parallel

      **Rust**

      .. code-block:: bash

         PYO3_PYTHON="$(command -v python)" bash GenADCS/backends/rust/build_extensions.sh
         cargo build --manifest-path GenADCS/backends/rust/Cargo.toml --workspace

      **Python**

      .. code-block:: bash

         python GenADCS/examples/quickstart.py

      Build and serve the documentation:

      .. code-block:: bash

         sphinx-build -W -b html docs/source _site
         python -m http.server 8000 -d _site

   .. tab-item:: Windows
      :sync: windows

      Use PowerShell with Python 3.10+, Git, Visual Studio Build Tools with the
      C++ workload, CMake, Ninja, and Rust (rustup) installed. Activate a
      native Windows virtual environment:

      .. code-block:: powershell

         git clone https://github.com/nscheuer/Generalized_ADCS.git
         cd Generalized_ADCS
         py -3 -m venv .venv
         .\.venv\Scripts\Activate.ps1
         python -m pip install -e '.[docs]' cmake ninja pybind11

      **C++**

      Run this block in a Developer PowerShell for Visual Studio with the
      virtual environment active. CMake obtains Eigen if it is not installed.

      .. code-block:: powershell

         .\.venv\Scripts\Activate.ps1
         cmake -S GenADCS/backends/cpp -B build/genadcs_cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$((Get-Command python).Source)"
         cmake --build build/genadcs_cpp --parallel

      **Rust**

      Run the extension build script in Git Bash from the same checkout and
      activated environment. Git Bash provides the Bash shell required by the
      script; Cargo comes from rustup.

      .. code-block:: bash

         source .venv/Scripts/activate
         export PYO3_PYTHON="$(command -v python)"
         bash GenADCS/backends/rust/build_extensions.sh
         cargo build --manifest-path GenADCS/backends/rust/Cargo.toml --workspace

      **Python**

      Back in PowerShell with the virtual environment active:

      .. code-block:: powershell

         .\.venv\Scripts\Activate.ps1
         python GenADCS/examples/quickstart.py

      Build and serve the documentation:

      .. code-block:: powershell

         .\.venv\Scripts\Activate.ps1
         sphinx-build -W -b html docs/source _site
         python -m http.server 8000 -d _site

   .. tab-item:: macOS
      :sync: macos

      Install Xcode Command Line Tools and Homebrew. Use Python 3.10+ rather
      than the system Python, and Python 3.10 to 3.12 for the Rust backend
      (Homebrew's ``python3`` may be newer).

      .. code-block:: bash

         xcode-select --install
         brew install eigen rust cmake ninja
         git clone https://github.com/nscheuer/Generalized_ADCS.git
         cd Generalized_ADCS
         python3 -m venv .venv
         source .venv/bin/activate
         python -m pip install -e '.[docs]' pybind11

      **C++**

      .. code-block:: bash

         cmake -S GenADCS/backends/cpp -B build/genadcs_cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')"
         cmake --build build/genadcs_cpp --parallel

      **Rust**

      .. code-block:: bash

         PYO3_PYTHON="$(command -v python)" bash GenADCS/backends/rust/build_extensions.sh
         cargo build --manifest-path GenADCS/backends/rust/Cargo.toml --workspace

      **Python**

      .. code-block:: bash

         python GenADCS/examples/quickstart.py

      Build and serve the documentation:

      .. code-block:: bash

         sphinx-build -W -b html docs/source _site
         python -m http.server 8000 -d _site

Open http://localhost:8000 after the documentation build. Stop the server with
Ctrl+C.

Documentation for each release
------------------------------

The published site has a version switcher in the sidebar. The latest
documentation, built from ``main``, sits at the site root; each release tag
``vX.Y.Z`` is built from that tag's own ``docs/source`` into ``/vX.Y.Z/``. The
docs workflow does this on every push to ``main`` with
``docs/build_historical_versions.py``, which also writes ``versions.json`` for
the switcher and adds the switcher to the archived pages. A new tag appears in
the switcher on the next deploy; nothing needs to be edited by hand.

To preview the switcher, add one or more releases to your build before serving
it. The switcher reads ``versions.json``, which browsers do not load from
``file://`` pages, so always serve the folder over HTTP:

.. code-block:: bash

   python docs/build_historical_versions.py _site --tags v0.2.2
   python -m http.server 8000 -d _site

Building every release takes several minutes; ``--tags`` limits it to the
releases you name.
