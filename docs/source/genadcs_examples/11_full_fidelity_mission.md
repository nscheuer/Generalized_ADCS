# 11 - Full-fidelity mission

Everything combined over one orbit: J2 gravity, drag, solar radiation
pressure, lunisolar gravity, gravity-gradient and residual-dipole torques,
an MEKF, reaction wheels, and OBC + ADCS state machines. This is the
flagship run the earlier examples each contribute one piece to.

## Runnable script

```{literalinclude} ../../../GenADCS/examples/genadcs_examples/11_full_fidelity_mission.py
:language: python
```

Run from the repository root:

```console
$ python GenADCS/examples/genadcs_examples/11_full_fidelity_mission.py
Rust: full-fidelity one-orbit mission, 569 samples
final pointing error: 0.249 deg
final attitude knowledge error: 0.266 deg
OBC mode: 0 -> 2 (checkout/detumble/nominal/safe)
final body rate: 0.0012 rad/s
```

## Figure

```{image} /_static/genadcs_examples/11_full_fidelity_mission.png
:alt: Four-panel figure from the Rust backend: pointing error, attitude knowledge error, body angular rate, and wheel momentum over one orbit.
```
