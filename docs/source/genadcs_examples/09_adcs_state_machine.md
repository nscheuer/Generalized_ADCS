# 09 - ADCS state machine

Detumble and pointing are sequenced by an ADCS state machine instead of
being separate runs: magnetorquers only (wheels gated off) for 20 s, then
nadir pointing with the wheels gated on and the magnetorquers off. The ADCS
alone owns the timeline; there is no OBC yet.

## Runnable script

```{literalinclude} ../../../GenADCS/examples/genadcs_examples/09_adcs_state_machine.py
:language: python
```

Run from the repository root:

```console
$ python GenADCS/examples/genadcs_examples/09_adcs_state_machine.py
Rust: detumble (0-20 s, wheels off) -> nadir (wheels on)
body rate: 0.0781 -> 0.0011 rad/s
final pointing error: 0.000 deg
```
