# 05 - Pointing with reaction wheels

Reaction wheels replace magnetorquers, and a pointing goal replaces
detumbling. An MRP-feedback controller with an L2 allocator first tracks
nadir, then switches to Sun pointing at 60 s. Onboard inputs are ideal, so
the controller and allocator can be judged without sensing or estimation.

## Runnable script

```{literalinclude} ../../../GenADCS/examples/genadcs_examples/05_pointing_reaction_wheels.py
:language: python
```

Run from the repository root:

```console
$ python GenADCS/examples/genadcs_examples/05_pointing_reaction_wheels.py
C: nadir (0-60 s) then Sun (60-120 s), 3 wheels, ideal inputs
final pointing error: 0.000 deg
final body rate: 0.0000 rad/s
```
