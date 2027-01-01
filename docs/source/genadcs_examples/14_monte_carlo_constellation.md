# 14 - Monte Carlo constellation

The sequence form of `simulate_mc`: lists of satellites, dynamics and
states, with a separate MCConfig per satellite -- different attitude, rate
and inertia scatter for the nadir imager and the Sun pointer. The ensemble
is sliced per member with `mc.satellite()` to report each one's final rates.

## Runnable script

```{literalinclude} ../../../GenADCS/examples/genadcs_examples/14_monte_carlo_constellation.py
:language: python
```

Run from the repository root:

```console
$ python GenADCS/examples/genadcs_examples/14_monte_carlo_constellation.py
Rust: 16 runs, failures=0
  sat_000: final |w| mean=0.00109 rad/s, max=0.00112 rad/s
  sat_001: final |w| mean=0.00128 rad/s, max=0.00544 rad/s
```

## Figure

```{image} /_static/genadcs_examples/14_monte_carlo_constellation.png
:alt: Mean +/- 1 sigma body rates of a two-satellite Monte Carlo constellation: sat_000 rates and sat_001 rate magnitude.
```
