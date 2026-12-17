Writing Documentation
=====================

The documentation is built with Sphinx. Pages are written in reStructuredText
or MyST Markdown; the API reference is assembled from docstrings and doc
comments in the three backends. To build it on your machine, see
:doc:`../local_build`.
Sphinx runs ``docs/generate_python_api.py`` to rebuild
``docs/source/backends/python_reference/``. Edit the Python docstrings for
those pages and maintain the component guides by hand.

The generator adds a backend tab when a matching Python module file exists
in that backend. A class exported directly from a compiled extension may
therefore appear only in the component guide. For example, maintain the
C++ and Rust entries in :doc:`../backends/hardware/goals` when adding a
pointing goal. Check the exported classes in each backend before marking
a feature unavailable.

API pages for the three backends
--------------------------------

Each backend component is documented once per concept under
``docs/source/backends/<area>/<component>.md`` in MyST Markdown, with
`sphinx-design <https://sphinx-design.readthedocs.io/>`__ tabs that switch
between Python, C++ and Rust:

- **Write the math once.** Put the governing equations and parameter meanings
  at the top of the page with ``$ ... $`` and ``$$ ... $$`` (the ``dollarmath``
  and ``amsmath`` MyST extensions are enabled in ``conf.py``).
- **Synchronized tabs.** Wrap the backend-specific API reference in a
  ``::::{tab-set}`` with ``:sync: python``, ``:sync: cpp`` and ``:sync: rust``.
  Choosing a language switches every tab set on the page and keeps the choice
  across pages.
- **Python:** use ``.. automodule::`` or ``.. autoclass::`` inside a fenced
  ``{eval-rst}`` block, and follow the docstring rules below.
- **C++:** document public classes and methods with ``///`` comments in the
  ``.hpp`` header, and expose them with ``.. cpp:class::`` and
  ``.. cpp:function::`` in the C++ tab.
- **Rust:** document public structs and methods with ``///`` comments in the
  ``.rs`` file, and list their signatures and behavior in the Rust tab.

Add the new page to its area's ``index.md`` toctree. A component that does not
exist in a backend yet should say so in that backend's tab.

All new public Python functions and classes **must** be included in the
module-level ``__all__`` declaration:

.. code-block:: python

   __all__ = ["MyClass", "my_function"]

Docstring rules
---------------

- Use raw strings (``r"""``) so LaTeX backslashes survive.
- Explain the math with equations.
- Reference other classes and methods with their full path, for example
  ``:class:`~GenADCS.backends.python.noise.gaussian_white_noise.GaussianWhiteNoise```.
- Use ``:param:``, ``:type:``, ``:return:`` and ``:rtype:`` fields.
- Tables must follow reST rules (no ``**`` markup inside them).
- End every docstring field list with a blank line.

AI-assisted docstrings
----------------------

This prompt helps generate docstrings that follow the rules above:

.. code-block:: text

    Write a Sphinx+LaTeX documentation for these classes and functions, including:
    - r""" strings
    - Full math explanation with equations
    - When referencing other classes or methods, use the full link :class:`~GenADCS.etc`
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
