Documentation Guidelines
========================

Overview
--------

The Generalized ADCS documentation is **auto-generated from Python class
and function docstrings** using Sphinx.

After building, the documentation can be viewed locally by opening the
generated ``index.html`` file in the build directory.

Building the Documentation
--------------------------

Ensure that the virtual environment is activated, then rebuild the
documentation from the ``docs`` directory:

.. code-block:: bash

   source .venv/bin/activate
   cd docs/
   make clean
   make html SPHINXOPTS="-W --keep-going"

On Windows, use ``make.bat html``. ``make html`` runs the ``sphinx-apidoc``
step from `Registering New Modules`_ before building, matching the GitHub
Actions docs build, so links to the API reference resolve locally. The ``-W``
flag treats all warnings as errors. **The build must complete without
reStructuredText errors.**

Documentation for each release
------------------------------

The published site has a version switcher in the sidebar. The latest
documentation, built from ``main``, sits at the site root; each release tag
``vX.Y.Z`` is built from that tag's own ``docs/source`` into ``/vX.Y.Z/``. The
docs workflow does this on every push to ``main`` with
``docs/build_historical_versions.py``, which also writes ``versions.json`` for
the switcher and adds it to the archived pages. A new tag therefore appears in
the switcher on the next deploy; nothing needs to be edited by hand.

To preview the switcher locally, build the latest docs, add one or more
releases, and serve the folder over HTTP (the switcher reads
``versions.json``, which browsers do not load from ``file://`` pages):

.. code-block:: bash

   sphinx-build -b html docs/source _site
   python docs/build_historical_versions.py _site --tags v0.2.2 v0.2.1
   python -m http.server -d _site

Viewing the Documentation
-------------------------

Open the generated documentation locally:

``docs/build/html/index.html``

Registering New Modules
-----------------------

When adding new Python modules, regenerate the API documentation:

.. code-block:: bash

   cd docs/
   sphinx-apidoc -f -e --maxdepth 1 -o source/ ../ADCS/

If modules were renamed or removed, delete the previously generated API pages
first so stale ones do not linger. Every top-level ``.rst`` file in
``docs/source/`` except ``index.rst`` is generated (and git-ignored), so this is
safe:

.. code-block:: bash

   cd docs/
   find source -maxdepth 1 -type f -name "*.rst" ! -name "index.rst" -delete
   sphinx-apidoc -f -e --maxdepth 1 -o source/ ../ADCS/

All new public functions and classes **must** be included in the module-level
``__all__`` declaration:

.. code-block:: python

   __all__ = ["MyClass", "my_function"]

AI-Assisted Documentation
-------------------------
You can use the following AI prompt to help generate docstrings for new functions:

.. code-block:: text

    Write a Sphinx+LaTeX documentation for these classes and functions, including:
    - r""" strings
    - Full math explanation with equations
    - When referencing other classes or methods, use the full link :class:`~ADCS.etc`
    - STRICTLY use :param:, :type:, :return:, :rtype:
    - When using or creating tables, follow reST rules, means no ** allowed
    - Every docstring field list must end with a blank line.
    Write only the function header and the documentation.

    Review your results and compare it with the rules above. If one of the rules is broken, notice and fix it.

Example
-------

.. code-block:: python

   def quat_diff(q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
       r"""
       Compute the relative quaternion between two attitudes.

       The quaternion error is defined as

       .. math::

           \mathbf{q}_{\mathrm{err}} =
           \mathbf{q}_0^{-1} \otimes \mathbf{q}_1

       The result is normalized and forced to have a non-negative scalar part,
       ensuring a unique minimal-angle representation.

       :param q0: Reference quaternion.
       :type q0: numpy.ndarray
       :param q1: Target quaternion.
       :type q1: numpy.ndarray
       :return: Relative quaternion mapping ``q0`` to ``q1``.
       :rtype: numpy.ndarray

       """
