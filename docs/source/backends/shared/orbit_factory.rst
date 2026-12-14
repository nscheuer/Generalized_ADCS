Orbit factory
=============

``random_circular_orbital_state`` draws a seeded, uniformly random circular
orbit of a given radius and returns the selected backend's ``OrbitalState``.
The same seed gives the same state in every backend.

.. code-block:: python

   from GenADCS import random_circular_orbital_state

   state = random_circular_orbital_state(6_878_137.0, rng=7, backend="Rust")

.. autofunction:: GenADCS.backends.shared.orbit_factory.random_circular_orbital_state
