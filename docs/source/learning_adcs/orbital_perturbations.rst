Orbits and Perturbations
========================

The attitude problem depends on where the spacecraft is: the Sun direction, the magnetic field and the air density all change along the orbit. This unit looks at two perturbations of a low Earth orbit: Earth's oblateness (J2), the largest perturbation, and atmospheric drag, the main non-conservative force, which sets orbital lifetime below about 600 km. Solar radiation pressure on the orbit is not covered here.

After this unit you should be able to:

- Describe how Earth's oblateness (J2 and higher zonal terms) perturbs an orbit, and compare two-body, J2 and J2–J6 propagation.
- Relate :math:`B = C_D A/m` (the inverse of the ballistic coefficient :math:`m/(C_D A)`) and SGP4's :math:`B^*` term to drag, and measure the resulting decay of a low orbit. (The SGP4 propagator itself is not implemented in GenADCS 0.3.0.)

.. toctree::
   :maxdepth: 1

   j2_perturbation
   sgp4_drag
