# 02 - Orbit and environment

The same bare spacecraft, now in an environment: Earth with the DE421
ephemeris and the IGRF14 magnetic field, plus J2 gravity. The new idea is
orbital propagation under a perturbation -- altitude and speed drift slowly
over 600 s instead of following a Keplerian ellipse.

## Runnable script

```{literalinclude} ../../../GenADCS/examples/genadcs_examples/02_orbit_and_environment.py
:language: python
```

Run from the repository root:

```console
$ python GenADCS/examples/genadcs_examples/02_orbit_and_environment.py
C: 121 samples over 600 s (J2 orbit)
altitude: 500.0 -> 498.0 km
speed: 7612.6 -> 7614.9 m/s
```
