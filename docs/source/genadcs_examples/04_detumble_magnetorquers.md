# 04 - Detumbling with magnetorquers

The first closed loop. Three magnetorquers and a magnetometer run a
single B-dot mode: the controller drives the magnetic dipole against the
measured field rate and damps the body rate. No wheels, no estimator, no
pointing goal -- detumbling only.

## Runnable script

```{literalinclude} ../../../GenADCS/examples/genadcs_examples/04_detumble_magnetorquers.py
:language: python
```

Run from the repository root:

```console
$ python GenADCS/examples/genadcs_examples/04_detumble_magnetorquers.py
Rust: B-dot detumble, magnetorquers only, 301 samples
body rate: 0.1118 -> 0.0278 rad/s
```
