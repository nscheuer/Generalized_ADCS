API Reference
=============

Every GenADCS component is documented once, with tabs for its Python, C++ and
Rust implementations. Choosing a language on one page switches the tabs on
every page. You build a simulation from the Python classes with
``from GenADCS import ...`` and choose the backend that runs it with
``simulate(..., backend="Python" | "C" | "Rust")``.

.. toctree::
   :maxdepth: 1

   state/index
   config/index
   hardware/index
   dynamics/index
   noise/index
   bias/index
   propagation/index
   solver/index
   helpers/index
