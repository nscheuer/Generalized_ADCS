# When a fine sensor sees a target outside the predicted field

Research draft for #940. Run `python -m benchmarks.fine_sensor_fov` from the checkout root with NumPy and SciPy installed. This calculation checks the public fine Earth and Sun sensor geometry. It then evaluates a local model in angle coordinates. It does not modify the hardware, filter, or flight software.

## Which information does a reading provide?

Both devices measure two angles, atan2(x, z) and atan2(y, z), for a forward direction in sensor coordinates. The physical half-angle in each plane is 0.10 rad. A target must be in the field **before** bias and noise are added. A reported angle can therefore exceed the limit. The experiment assumes a visible source, no false positives, and detection everywhere inside the field. It excludes a source behind the sensor, an eclipse and clipped readings.

Let a be the two geometric angles, b an independent constant angle bias and z the reading. The prior over a is Gaussian with 0.01 rad standard deviation on each axis and correlation 0.65. The measurement is z = a + b + v with independent Gaussian noise of standard deviation 0.001 rad per axis.

- **Gate** skips an available reading if the prior mean lies outside the field. Otherwise it applies the ordinary angle correction.
- **Angles** uses that correction for every observed target in this forward-facing example. Marginalizing independent Gaussian bias adds its prior covariance to the measurement noise for a single observation.
- **Both** conditions on the detection as well. The posterior is proportional to the prior times the angular likelihood times the indicator that a lies inside the field. The indicator constrains a, never z or a + b. The script integrates one coordinate by Gaussian quadrature and the other using conditional normal moments. The 384 and 512 point results must agree within the tolerances in the script.

This is the ideal detection special case of [Fritsch and DeMars, equations 19–20](https://amostech.com/TechnicalPapers/2021/Poster/Fritsch.pdf#page=5). [LeGrand and Ferrari](https://arxiv.org/abs/2207.11356) discuss the distribution changes caused by bounded fields of view.

## One observation

Each row uses 4,000 detected targets from a matched prior. Each entry gives per-axis RMS error in degrees and mean two-angle normalized estimation error squared (NEES). A calibrated two-angle estimate should average 2. These are errors of geometric angles, not full spacecraft attitude errors.

| Prior mean in rad | Bias SD in rad | Gate | Angles | Both |
|---|---:|---:|---:|---:|
| (0.11, 0.11) | 0 | 0.988 / 4.00 | 0.057 / 2.01 | 0.054 / 1.99 |
| (0.11, 0.11) | 0.010 | 0.988 / 4.01 | 0.480 / 2.62 | 0.251 / 2.00 |
| (0.11, 0.00) | 0.010 | 0.820 / 3.49 | 0.450 / 2.69 | 0.302 / 2.04 |
| (0.09, 0.09) | 0.010 | 0.360 / 1.80 | 0.360 / 1.80 | 0.341 / 2.01 |

## What more readings can resolve

The static single-axis case starts with a deliberately inconsistent prior. True angle and bias are zero, but the prior mean is 0.20 rad with a standard deviation of 0.01 rad. For n readings at the same geometry, only the independent noise variance divides by n. The fixed bias variance stays in the likelihood. The fixed field constraint applies once.

After 1,000 observations, with known bias, both updates give about 0.0012° angle error. With bias SD 0.01 rad, the angle-only update gives 5.73° error and −5.73° inferred bias. Including detection gives 5.41° and −5.41°. The small residual hides two large cancelling errors. A second independent reference or useful changes in geometry can help resolve them.

Before changing defaults, test how the selection update propagates to attitude, bias and their cross-covariance in the nonlinear filters. Check accuracy under motion, known and unknown calibration, and ambiguous or rear-facing predictions. These local results do not justify an automatic reset.
