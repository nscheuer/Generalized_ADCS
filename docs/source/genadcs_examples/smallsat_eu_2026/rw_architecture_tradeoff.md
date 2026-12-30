# Reaction Wheel Architecture Tradeoff

This study compares three actuator architectures on the same 4 kg 3U CubeSat
using **identical** control laws, orbit, initial-condition distributions, and
pointing goals across **100-trial Monte Carlo** ensembles (`1,000 s` horizon,
**Rust** backend):

- **3+0 (MTQ-only):** three orthogonal magnetorquers (`0.2` A·m² each).
- **3+1 (MTQ + 1 RW):** adds one Z-axis reaction wheel (`τ_max = 0.23` mN·m, `h_max = 3.5` mN·m·s, `J = 5.7e-6` kg·m²).
- **3+3 (MTQ + 3 RW):** three orthogonal reaction wheels plus the three magnetorquers.

All three configurations share the exact same `AttitudeController`
(`MRPFeedbackLinearized(kp=2e-3, kd=1.5e-2)` + `Passthrough()` +
`LPAllocator()`). The linear-programming allocator automatically adapts to
whichever actuators are present without modifying the control law.

## Results (100-trial Monte Carlo, 1,000 s)

| Configuration | Mean Final Error (deg) | % < 1° | % < 5° |
|---|---:|---:|---:|
| **3+0 (MTQ-only)** | 89.48 | 0% | 0% |
| **3+1 (MTQ + 1 RW)** | 31.90 | 23% | 27% |
| **3+3 (MTQ + 3 RW)** | 0.02 | 100% | 100% |

```{image} /_static/genadcs_examples/smallsat_eu_2026/rw_architecture_tradeoff.png
:alt: Three side-by-side panels showing mean pointing error and plus-or-minus one-sigma shaded band over 1000 seconds for 100-trial Monte Carlo runs on the Rust backend: 3+0 MTQ-only oscillating near 90 deg, 3+1 MTQ plus 1 RW holding near 32 deg, and 3+3 MTQ plus 3 RW converging cleanly to 0.02 deg.
```

## Runnable script

```{literalinclude} ../../../../GenADCS/examples/genadcs_examples/smallsat_eu_2026/rw_architecture_tradeoff.py
:language: python
```

Run from the repository root:

```console
$ python GenADCS/examples/genadcs_examples/smallsat_eu_2026/rw_architecture_tradeoff.py
Configuration        Mean (deg)  % < 1 deg  % < 5 deg
------------------------------------------------------
3+0 (MTQ-only)            89.48         0%         0%
3+1 (MTQ + 1 RW)          31.90        23%        27%
3+3 (MTQ + 3 RW)           0.02       100%       100%
```
