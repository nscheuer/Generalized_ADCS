# 01 - Satellite geometry

A 3U CubeSat (10 x 10 x 30 cm, 4 kg) with its six outer panels, and
nothing else. There is no ADCS hardware, so the spacecraft tumbles torque-free
and its body-rate magnitude stays constant -- the baseline every later
example departs from. The magnitude is constant only because this body is
axisymmetric (Ixx = Iyy). For a general body it varies, while the kinetic
energy and the angular momentum magnitude are still conserved.

## Runnable script

```{literalinclude} ../../../GenADCS/examples/genadcs_examples/01_satellite_geometry.py
:language: python
```

Run from the repository root:

```console
$ python GenADCS/examples/genadcs_examples/01_satellite_geometry.py
Rust: 3U mass 4.0 kg, 6 panels, 121 samples
torque-free body rate: 0.1118 -> 0.1118 rad/s (change -1.02e-10)
final attitude quaternion: [-0.378056 -0.172515 -0.093818 -0.904716]
```
