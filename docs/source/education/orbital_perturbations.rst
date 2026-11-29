Orbits and Perturbations
========================

The attitude problem depends on where the spacecraft is: the Sun direction, the magnetic field and the air density all change along the orbit. This unit looks at the two largest perturbations of a low Earth orbit. SGP4 represents drag through its aggregate :math:`B^*` term; solar radiation pressure on the orbit is not modeled here.

After this unit you should be able to:

- Describe how Earth's oblateness (J2 and higher zonal terms) perturbs an orbit, and compare two-body, J2 and J2–J6 propagation.
- Relate SGP4's :math:`B^*` drag term to the ballistic coefficient and observe the resulting decay of the semi-major axis.

.. toctree::
   :maxdepth: 1

   j2_perturbation
   sgp4_drag
