# Plotting and the 3-D viewer

A `SimulationResult` is the same whichever backend produced it, so the same
plotting, saving and viewing code works for all three.

## Plots

`plot(result, *subplots)` draws one panel per subplot and returns a Matplotlib
figure. GenADCS ships ready-made subplots for attitude, rates, orbit, sensors,
estimator diagnostics, control commands and modes, all in
`GenADCS.backends.shared.plotting`.

```{literalinclude} ../../../GenADCS/examples/learning_genadcs/plotting.py
:language: python
:start-at: "# 1. Plots"
:end-before: "# 2. Results"
```

```{image} /_static/learning_genadcs/attitude_and_rate.png
:alt: Two panels. Top, the attitude quaternion components oscillating as the spacecraft tumbles. Bottom, the body angular rates around plus or minus 0.02 rad/s.
```

To compare runs, such as a Monte Carlo set, pass a list of results and a mode:
`plot([r1, r2, ...], AttitudePlot(), mode="1sigma")`. The modes are
`"single"`, `"spaghetti"`, `"1sigma"` and `"10-90"`.

The fields a subplot needs must be switched on in `ResultsFormat`. If one is
missing, the panel shows a message instead of failing the whole figure.

## Saving results

```{literalinclude} ../../../GenADCS/examples/learning_genadcs/plotting.py
:language: python
:start-at: "# 2. Results"
:end-before: "# 3. The 3-D"
```

`SimulationResult.save` writes HDF5. A file saved from one backend loads in any
other.

## The 3-D viewer

The viewer replays a run in 3-D, with Earth, the Sun, the spacecraft body
axes and sensor fields of view. It reads `.vizlog` files:

```{literalinclude} ../../../GenADCS/examples/learning_genadcs/plotting.py
:language: python
:start-at: "# 3. The 3-D"
```

The viewer can also be opened straight from a script:
`viewer(result, ephem=environment.ephemeris)`, imported from
`GenADCS.backends.shared.viewer`. It runs in its own window and doesn't block
the script.

The viewer is a separate program. Install it once with
`python -m GenADCS.backends.shared.viewer install-viewer`.

To make a video without opening a window, use `render_video` with a camera
path:

```python
from GenADCS.backends.shared.viewer.render import CameraKey, RenderJob, render_video

job = RenderJob(
    duration_s=12, fps=30,
    keys=[
        CameraKey(at=0, mode="orbit", frame="lvlh", dist_m=1.5, yaw_deg=-140, pitch_deg=18),
        CameraKey(at=8, mode="orbit", frame="lvlh", dist_m=2.0e6, yaw_deg=-60, pitch_deg=30),
    ],
)
render_video("tumble.vizlog", job, "tumble.gif", codec="gif")
```

By default the spacecraft is drawn as boxes built from its panels. To draw it
as one of the NASA models in the viewer's model menu, download the model once
and name it in the job:

```bash
python -m GenADCS.backends.shared.viewer.assets.spacecraft          # list the models
python -m GenADCS.backends.shared.viewer.assets.spacecraft icecube  # download one
```

```python
job = RenderJob(duration_s=12, model="icecube", model_turns=["x"], keys=[...])
```

The model is scaled to the size of the simulated spacecraft. `model_turns`
turns it in 90° steps about the body axes, in order, the same as the rotate
buttons in the viewer, so that it lines up with the satellite's body frame.

The same is available on the command line:
`python -m GenADCS.backends.shared.viewer render --help`.
