# 12 - Monte Carlo, single satellite

One satellite, many initial conditions. A single MCConfig randomizes
the initial quaternion, body rate, inertia and pointing goal over 16 runs,
and the figure shows the pointing error as mean +/- 1 sigma -- the ensemble
view that a single trajectory cannot give.

## Runnable script

```{literalinclude} ../../../GenADCS/examples/genadcs_examples/12_monte_carlo_single.py
:language: python
```

Run from the repository root:

```console
$ python GenADCS/examples/genadcs_examples/12_monte_carlo_single.py
Rust: 16 MC runs, failures=0
median final pointing error: 0.000 deg (max 0.000 deg)
```

## Figure

```{image} /_static/genadcs_examples/12_monte_carlo_single.png
:alt: Pointing error of 16 Monte Carlo runs on the Rust backend, shown as mean +/- 1 sigma over 120 seconds.
```
