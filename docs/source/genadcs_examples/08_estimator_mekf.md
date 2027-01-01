# 08 - Attitude estimation with an MEKF

The B-dot detumble of 04 now runs on estimates instead of truth. An
AttitudeMEKF fuses the magnetometer and gyroscope of 03, starting 0.1 rad
off in attitude, and the absolute knowledge error shows the filter converge
while the spacecraft detumbles.

## Runnable script

```{literalinclude} ../../../GenADCS/examples/genadcs_examples/08_estimator_mekf.py
:language: python
```

Run from the repository root:

```console
$ python GenADCS/examples/genadcs_examples/08_estimator_mekf.py
Rust: MEKF (magnetometer + gyroscope), estimated onboard inputs
attitude knowledge error: 1.041 -> 0.031 deg
body rate: 0.1118 -> 0.0630 rad/s
```
