# 06 - Coordinate tracking

A geographic goal instead of nadir or Sun: the body +Z axis tracks a
latitude/longitude point (42.36, -71.06) using three magnetorquers and a
single Z reaction wheel. The LP allocator splits the commanded torque
between the two actuator types, a constrained-allocation problem the
3-wheel setup of 05 does not have.

## Runnable script

```{literalinclude} ../../../GenADCS/examples/genadcs_examples/06_coordinate_tracking.py
:language: python
```

Run from the repository root:

```console
$ python GenADCS/examples/genadcs_examples/06_coordinate_tracking.py
Rust: 3+1 coordinate tracking (42.36, -71.06), 501 samples
final pointing error: 1.108 deg
final wheel momentum: [-0.00046575] N m s
```

## Figure

```{image} /_static/genadcs_examples/06_coordinate_tracking.png
:alt: Four-panel figure from the Rust backend: target pointing error, body angular velocity, commanded Z-wheel torque, and commanded magnetorquer dipole over 500 seconds.
```
