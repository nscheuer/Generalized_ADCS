# 13 - Constellation

Three identical Sun-pointing satellites propagate in one call, in three
different orbit planes (equatorial, 45 deg, near-polar) from a common epoch.
One dynamics configuration is broadcast to all three, so the difference
between the members is purely their orbits.

## Runnable script

```{literalinclude} ../../../GenADCS/examples/genadcs_examples/13_constellation.py
:language: python
```

Run from the repository root:

```console
$ python GenADCS/examples/genadcs_examples/13_constellation.py
C: 3 satellites, 301 samples each
  sat_000 (equatorial): final Sun pointing error 0.000 deg
  sat_001 (45 deg): final Sun pointing error 0.000 deg
  sat_002 (near-polar): final Sun pointing error 0.000 deg
```

## Figure

```{image} /_static/genadcs_examples/13_constellation.png
:alt: Pointing error for each of three identical satellites in different orbit planes, plus the body rate of sat_000.
```
