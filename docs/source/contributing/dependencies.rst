Development dependencies and versions
======================================

Choose one Python environment
-----------------------------

The root ``pyproject.toml`` defines what users install. Standard Python
test jobs install the project and its test dependencies with pip. For local
work use a clean CPython 3.15 environment so the native build and the
documentation tools can run together.

* To use the same pip inputs as the coverage and Sphinx jobs, install the
  development pins from ``requirements.txt`` and then the editable package.
  The docs job also installs ``docs/requirements.txt``.

  .. code-block:: bash

     python -m pip install -r requirements.txt
     python -m pip install --no-deps -e .
     python -m pip install -r docs/requirements.txt

* To reproduce a dependency resolution with uv, use the checked-in
  ``uv.lock`` in a separate environment. It resolves the declared project
  extras across supported Python versions. Its package versions can differ
  from the pip pins above.

  .. code-block:: bash

     uv sync --locked --python 3.15 --extra dev --extra docs --extra test-oracles

Both workflows still need the native toolchains for a source build. See
:doc:`../local_build` for the build commands. After editing Python package
dependencies, run ``uv lock``, review the lock diff and check the pip pins.
Linux CI checks the committed resolution with ``uv lock --check --offline``.

Rust workspace
--------------

All crates share ``GenADCS/backends/rust/Cargo.lock``. Run Cargo with
``--locked`` for normal builds. For intentional dependency updates, regenerate
the workspace lock and review its diff. Crates with a local ``pyproject.toml``
also support ``maturin develop --locked`` from the crate directory for work
on a single extension. The complete backend uses ``build_extensions.sh``.

Preparing a release
-------------------

Update ``project.version`` in the root ``pyproject.toml`` and
``workspace.package.version`` in ``GenADCS/backends/rust/Cargo.toml``.
Sphinx reads the checkout's Python version metadata. Rust packages inherit
the workspace version and maturin reads it from Cargo. Refresh both locks
and verify that the release numbers agree.

.. code-block:: bash

   uv lock
   cargo metadata --manifest-path GenADCS/backends/rust/Cargo.toml --format-version 1
   python .github/scripts/check_versions.py
