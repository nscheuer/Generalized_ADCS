# 07 - Desaturation and allocators

Four wheels on a pyramid add redundancy, so the allocator and momentum
management matter. An L-infinity allocator distributes torque over the four
wheels while Hogan-Schaub desaturation uses the wheel nullspace and the
magnetorquers to bring the accumulated wheel momentum back down. The two act
on different time scales. Nullspace redistribution takes the norm from 0.1975
to about 0.057 N m s in the first minute. The rest is net momentum, which only
the magnetorquers can dump, and that takes about half of the one-orbit run.

## Runnable script

```{literalinclude} ../../../GenADCS/examples/genadcs_examples/07_desaturation_and_allocators.py
:language: python
```

Run from the repository root:

```console
$ python GenADCS/examples/genadcs_examples/07_desaturation_and_allocators.py
C: 4-wheel pyramid, L-inf allocator + Hogan-Schaub desaturation
wheel momentum ||h||: 0.1975 -> 0.0002 N m s
final pointing error: 0.000 deg
```
