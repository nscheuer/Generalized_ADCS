Local Build
===========

How to build this documentation site on your own machine, for example to check
a change before opening a pull request.

Set up
------

Start from a source checkout with the Python backend installed (see
:doc:`installation/index`), then add the documentation tools:

.. code-block:: bash

   source venv/bin/activate
   python -m pip install -r docs/requirements.txt

The API reference shows Python, C++ and Rust tabs. The Python pages build from
the source alone; the C++ and Rust tabs import the compiled extension modules,
so build those backends first if you are working on them:

.. code-block:: bash

   just -f build.cpp.just build
   just -f build.rust.just build

Build and view
--------------

From the repository root:

.. code-block:: bash

   sphinx-build -b html docs/source _site
   python -m http.server 8000 -d _site

Then open http://localhost:8000. After editing a page, run ``sphinx-build``
again and refresh. Delete ``_site/`` when you are done; it is not part of the
repository.

Add ``-W --keep-going`` to treat every warning as an error, as the docs
workflow does on GitHub.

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
