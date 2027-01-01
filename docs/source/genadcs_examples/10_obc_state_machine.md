# 10 - OBC state machine

An OBC state machine supervises the ADCS modes of 09. The mission
checks out with actuators off, detumbles, then enters nominal Sun pointing
(with a downlink submode for a ground station in view) via a telecommand or
a low-rate condition, and FDIR drops it into safe mode on excess rate.

This 600 s run does not reach the downlink submode, because it ends before the
ground station comes into view, and the body rate never trips FDIR. Safe mode
is entered by the `ENTER_SAFE` telecommand at 480 s.

## Runnable script

```{literalinclude} ../../../GenADCS/examples/genadcs_examples/10_obc_state_machine.py
:language: python
```

Run from the repository root:

```console
$ python GenADCS/examples/genadcs_examples/10_obc_state_machine.py
C: OBC + ADCS state machines, 121 samples
  t =      0 s   OBC checkout           ADCS detumble
  t =     60 s   OBC detumble           ADCS detumble
  t =    240 s   OBC nominal.sun_point  ADCS sun_point
  t =    480 s   OBC safe_mode          ADCS safe
final body rate: 0.0007 rad/s
```
