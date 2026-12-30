# 3+1 Coordinate Tracking

GenADCS 3.0 equivalent of the SmallSat EU 2026 *3+1 Coordinate Tracking*
example, running on the **Rust** backend.

A 4 kg 3U CubeSat (`J = diag(0.03, 0.03, 0.01)` kg·m²) carries **three
orthogonal magnetorquers** (`0.2` A·m² each), **one Z-axis reaction wheel**
(`J = 5.7e-6` kg·m², `τ_max = 0.23` mN·m, `h_max = 3.5` mN·m·s), and a
3-axis magnetometer. It tracks **Boston** (`42.36°N, -71.06°E`) with body
`+Z` using an `AttitudeController` pipeline (`MRPFeedbackLinearized` +
`Passthrough` + `LPAllocator`) for `500 s` at `dt = 1.0 s`.

## Runnable script

```{literalinclude} ../../../../GenADCS/examples/genadcs_examples/smallsat_eu_2026/three_plus_one_coordinate_tracking.py
:language: python
```

Run from the repository root:

```console
$ python GenADCS/examples/genadcs_examples/smallsat_eu_2026/three_plus_one_coordinate_tracking.py
```

## Plotting results

```{image} /_static/genadcs_examples/smallsat_eu_2026/three_plus_one_coordinate_tracking.png
:alt: Four-panel figure from the Rust backend showing target pointing error to Boston, body angular velocity components (x, y, z), commanded Z-axis reaction wheel torque, and commanded three-axis magnetorquer dipole over 500 seconds.
```

## 3-D viewer screenshot

```{image} /_static/genadcs_examples/smallsat_eu_2026/godot_3u_hardware.png
:alt: Godot 3-D viewer screenshot of the 3U CubeSat (long axis along +Z) at t = 85 s in High quality preset with the GUI visible, showing only the three orthogonal magnetorquers and single Z-axis reaction wheel inside the translucent body and the Boresight vector pointed toward Earth.
```
