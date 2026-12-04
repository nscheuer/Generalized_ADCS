# Plotting results

`plot()` in `GenADCS.backends.shared.plotting` turns one `SimulationResult`—or
a list of runs—into a multi-panel Matplotlib figure using composable `Subplot`
classes. Because `SimulationResult` has the same schema on every backend, the
same plotting code works for Python, C++, and Rust runs.

```{image} /_static/diagrams/plotting_results-light.svg
:class: only-light
:alt: ResultsFormat selects which fields SimulationResult records, then plot() combines SimulationResult with built-in Subplot classes to return a Matplotlib figure and axes.
```

```{image} /_static/diagrams/plotting_results-dark.svg
:class: only-dark
:alt: ResultsFormat selects which fields SimulationResult records, then plot() combines SimulationResult with built-in Subplot classes to return a Matplotlib figure and axes.
```

## Basic usage

Pass a `SimulationResult` followed by one or more `Subplot` instances.
`plot()` returns `(fig, axes)` so you can save or customize the figure with
standard Matplotlib calls:

```{literalinclude} ../../../GenADCS/examples/learning_genadcs/plotting.py
:language: python
:start-at: "# 1. Plots"
:end-before: "# 2. Results"
```

```{image} /_static/learning_genadcs/attitude_and_rate.png
:alt: Two panels. Top, the attitude quaternion components oscillating as the spacecraft tumbles. Bottom, the body angular rates around plus or minus 0.02 rad/s.
```

## Built-in subplot classes

All 73 built-in subplot classes live in `GenADCS.backends.shared.plotting` (see {doc}`/backends/shared/plotting`):

| Category | `Subplot` classes |
|---|---|
| **Attitude & rates** | {doc}`/backends/shared/plots/AttitudePlot`, {doc}`/backends/shared/plots/SatelliteAttitudeQuaternionPlot`, {doc}`/backends/shared/plots/SatelliteAttitudeQXPlot`, {doc}`/backends/shared/plots/SatelliteAttitudeQYPlot`, {doc}`/backends/shared/plots/SatelliteAttitudeQZPlot`, {doc}`/backends/shared/plots/SatelliteAttitudeQWPlot`, {doc}`/backends/shared/plots/EulerAnglePlot`, {doc}`/backends/shared/plots/MRPPlot`, {doc}`/backends/shared/plots/RodriguezPlot`, {doc}`/backends/shared/plots/RatePlot`, {doc}`/backends/shared/plots/BodyAngularRatePlot`, {doc}`/backends/shared/plots/InertialAngularRatePlot`, {doc}`/backends/shared/plots/AngularMagnitudePlot` |
| **Orbit & environment** | {doc}`/backends/shared/plots/PositionPlot`, {doc}`/backends/shared/plots/VelocityPlot`, {doc}`/backends/shared/plots/AltitudePlot`, {doc}`/backends/shared/plots/LatLonPlot`, {doc}`/backends/shared/plots/SunVectorPlot`, {doc}`/backends/shared/plots/EarthVectorPlot`, {doc}`/backends/shared/plots/EclipseStatePlot`, {doc}`/backends/shared/plots/AtmosphericDensityPlot`, {doc}`/backends/shared/plots/RelativeAtmosphericVelocityPlot`, {doc}`/backends/shared/plots/MagneticFieldPlot`, {doc}`/backends/shared/plots/MagneticFieldMagnitudePlot` |
| **Actuators & dynamics** | {doc}`/backends/shared/plots/WheelMomentumPlot`, {doc}`/backends/shared/plots/WheelSpeedPlot`, {doc}`/backends/shared/plots/ForcePlot`, {doc}`/backends/shared/plots/TorquePlot`, {doc}`/backends/shared/plots/JForcePlot`, {doc}`/backends/shared/plots/AerodynamicForcePlot`, {doc}`/backends/shared/plots/AerodynamicTorquePlot`, {doc}`/backends/shared/plots/SRPForcePlot`, {doc}`/backends/shared/plots/SRPTorquePlot`, {doc}`/backends/shared/plots/LunisolarForcePlot`, {doc}`/backends/shared/plots/GravityGradientTorquePlot`, {doc}`/backends/shared/plots/MagneticTorquePlot` |
| **Sensors** | {doc}`/backends/shared/plots/GyroscopePlot`, {doc}`/backends/shared/plots/MagnetometerPlot`, {doc}`/backends/shared/plots/StarTrackerPlot`, {doc}`/backends/shared/plots/CoarseSunSensorPlot`, {doc}`/backends/shared/plots/FineSunSensorPlot`, {doc}`/backends/shared/plots/FineEarthSensorPlot`, {doc}`/backends/shared/plots/GNSSPositionPlot`, {doc}`/backends/shared/plots/GNSSVelocityPlot`, {doc}`/backends/shared/plots/AccelerometerPlot` |
| **Estimator & diagnostics** | {doc}`/backends/shared/plots/EstimatedAttitudePlot`, {doc}`/backends/shared/plots/EstimatedRatePlot`, {doc}`/backends/shared/plots/EstimatedAttitudeCovariancePlot`, {doc}`/backends/shared/plots/EstimatedRateCovariancePlot`, {doc}`/backends/shared/plots/EstimatedBiasPlot`, {doc}`/backends/shared/plots/EstimatedInertiaPlot`, {doc}`/backends/shared/plots/EstimatedResidualDipolePlot`, {doc}`/backends/shared/plots/EstimatedExternalTorquePlot`, {doc}`/backends/shared/plots/AbsoluteKnowledgeErrorQuaternionPlot`, {doc}`/backends/shared/plots/AbsoluteKnowledgeErrorRatePlot`, {doc}`/backends/shared/plots/MeasurementInnovationPlot`, {doc}`/backends/shared/plots/MeasurementInnovationCovariancePlot`, {doc}`/backends/shared/plots/NormalizedInnovationSquaredPlot`, {doc}`/backends/shared/plots/NormalizedEstimationErrorSquaredPlot`, {doc}`/backends/shared/plots/MeasurementResidualPlot`, {doc}`/backends/shared/plots/KalmanGainPlot` |
| **Guidance, control & modes** | {doc}`/backends/shared/plots/GoalAttitudePlot`, {doc}`/backends/shared/plots/GoalRatePlot`, {doc}`/backends/shared/plots/FeedforwardTorquePlot`, {doc}`/backends/shared/plots/FeedforwardAttitudePlot`, {doc}`/backends/shared/plots/FeedforwardRatePlot`, {doc}`/backends/shared/plots/ReferenceTorquePlot`, {doc}`/backends/shared/plots/CommandedWheelTorquePlot`, {doc}`/backends/shared/plots/CommandedMagneticDipolePlot`, {doc}`/backends/shared/plots/AbsolutePointingErrorPlot`, {doc}`/backends/shared/plots/AttitudeControlErrorPlot`, {doc}`/backends/shared/plots/OBCModePlot`, {doc}`/backends/shared/plots/ADCSModePlot` |

:::{admonition} Missing fields are safe
:class: note

Each `Subplot` reads the corresponding field enabled in `ResultsFormat`. If a
field was not recorded, `plot()` prints an `"Unable to plot data"` message in
that panel instead of failing the whole figure.
:::

## Comparing multiple runs (ensemble modes)

To compare a Monte Carlo batch or runs across backends, pass a list of
`SimulationResult` objects and choose a `mode`:

```python
from GenADCS.backends.shared.plotting import (
    AttitudePlot,
    BodyAngularRatePlot,
    plot,
)

fig, axes = plot(
    [result_1, result_2, result_3],
    AttitudePlot(title="Attitude dispersion"),
    BodyAngularRatePlot(title="Body rate dispersion"),
    mode="1sigma",          # "single", "spaghetti", "1sigma", or "10-90"
    layout=(1, 2),          # 1 row, 2 columns
    title="Monte Carlo ensemble",
    figure_kwargs={"figsize": (12, 4)},
)
```

- `"single"`: plots a single `SimulationResult` (default).
- `"spaghetti"`: overlays every run in the list.
- `"1sigma"`: plots the mean and ±1σ envelope across runs.
- `"10-90"`: plots the median and 10th–90th percentile band.
