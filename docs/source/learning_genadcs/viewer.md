---
myst:
  html_meta:
    description: "Interactive 3-D Godot viewer for GenADCS simulations: installation, GUI controls, spacecraft models, quality presets, and runnable examples."
---

# The 3-D viewer

GenADCS includes a standalone 3-D viewer built on Godot 4.7.2 for inspecting
spacecraft attitude, orbital motion, sensor fields of view, actuators, and
state-machine transitions over time.

```{image} /_static/learning_genadcs/viewer_annotated.png
:alt: Annotated screenshot of the GenADCS 3-D viewer showing the spacecraft over Earth, top-left quality and model controls, top-right overlay toggles, and bottom timeline dock with 9 numbered callouts.
```

## Installing the viewer

Install the viewer binary once with:

```bash
python -m GenADCS.backends.shared.viewer install-viewer
```

The binary is cached per user (for example under `~/.cache/generalized_adcs` on
Linux). On first launch, if planetary textures are not yet cached, the viewer
prompts in the terminal to download optional 2K and 8K planet maps; declining
still runs the viewer with built-in flat colors and procedural stars.

## LVLH in the viewer

The timeline and orbit triad use +X along track, +Y opposite the orbit normal
and +Z toward Earth. For example, a nadir vector is `(0, 0, 1)` here and
`(-1, 0, 0)` in the [library LVLH frame](../backends/helpers/math/frames.md).
To compare attitude angles, change the reference axes of the attitude matrix
before extracting the angles. Reordering the angles alone will give the wrong result.

## GUI controls

The numbers below match the callouts in the screenshot above:

1. **Drag to rotate camera** — Left-drag or right-drag anywhere in the 3-D
   viewport to orbit around the focused object. Use the mouse wheel to zoom
   logarithmically from spacecraft scale out past the Moon. Press `1`, `2`, `3`
   for spacecraft-centered LVLH, inertial, or body frames, or `4` for
   Earth-centered view.
2. **Activate / deactivate overlays** — Click a chip in the top-right bar
   (`Vectors`, `Labels`, `Axes`, `Tracks`, `Hardware`) to toggle that group, or
   click its dropdown arrow (`▾`) to toggle individual items. Shortcuts: `V`
   (vectors), `A` (axes), `G` (tracks), `O` (all overlays). The goggles icon
   below the chips toggles always-day lighting.
3. **Scroll / zoom timeline** — Scroll the mouse wheel over the timeline to
   zoom around the cursor. Hold `Shift` + wheel or right-drag to pan, and click
   the fit button (`|↔|`, or press `F`) to fit the full run.
4. **Click to select time in timeline** — Click anywhere on the timeline track
   to seek to that time (snapping to nearby logged samples). Press `Space` to
   play/pause, `Left`/`Right` to step one sample, or `Shift+Left`/`Shift+Right`
   to jump between eclipse or state events. Click the timestamp (or press `T`)
   to type a time directly.
5. **Timeline shows Sun and state machine status** — The timeline lanes display
   lighting (`Sun`: sunlit, penumbra, umbra), state-machine lanes (`OBC State`,
   `ADCS State`, `Goal`), and any configured ground-station passes.
6. **Speed up or slow down time** — Click the playback rate pill (e.g. `60×`)
   to pick a speed from `-1000×` to `10000×`, or press `,` (slower) and `.`
   (faster).
7. **Click satellite or celestial body to focus camera there** — Click on the
   spacecraft, Earth, the Moon, the Sun, or a planet and choose **Focus on
   Object** to center the camera on that body.
8. **Reset camera button** — Click the camera icon in the timeline toolbar (or
   press `Home`) to return to the default spacecraft LVLH view.
9. **Reset time button** — Click `|<` at the far left of the timeline toolbar
   (or press `R`) to jump back to the simulation start and pause.

Press `H` at any time inside the viewer to toggle the built-in keyboard
shortcut reference.

## Spacecraft models and quality presets

The top-left HUD bar provides controls for appearance and rendering quality:

- **Quality preset (`quality:`)** — Switch between `Low`, `Balanced`, and
  `High` (or cycle with `Q`). `Low` is the default and uses 2K planet maps;
  `High` automatically upgrades to 8K planet maps when cached and enables
  higher-detail rendering.
- **Spacecraft model (`model:`)** — By default the viewer renders `Simulation`
  (panels and geometry from your model) or `Box`. You can also select built-in
  NASA `.glb` spacecraft models (`CloudSat (C)`, `CubeSat 1 RU`,
  `CubeSat 2 RU`, `CubeSat - ICECube`, `CubeSat MiRaTa`, `ICESat-2`, `MMS (B)`).
  Selecting a NASA model downloads and converts its `.glb` on demand after a
  terminal prompt, or you can pre-fetch them from the command line:

  ```bash
  python -m GenADCS.backends.shared.viewer.assets.spacecraft          # list models
  python -m GenADCS.backends.shared.viewer.assets.spacecraft icecube  # download one
  ```

- **Model alignment (`↻X`, `↻Y`)** — Rotate the loaded `.glb` mesh in 90° steps
  around the body X or Y axis to align it with your spacecraft's body frame.

## Running a simulation and opening the viewer

Pass a `SimulationResult` and ephemeris directly to `viewer()` to launch the
3-D viewer in a non-blocking window, or export a `.vizlog` directory with
`results_to_vizlog()` to inspect or share later:

```python
import numpy as np

from GenADCS import (
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.shared.viewer import results_to_vizlog, viewer

geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
environment = Environment(planetary_body=Earth(), ephemeris=DE421())
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, -0.015, 0.02)),
    orbit=OrbitalState.from_cartesian(
        position=(6_878_137.0, 0.0, 0.0),
        velocity=(0.0, 7_612.6, 0.0),
        julian_date=2_461_000.5,
    ),
)

result = simulate(
    Satellite(geometry=geometry),
    environment,
    DynamicsConfig(forces=[], torques=[]),
    initial,
    CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=1_200.0, progress=False),
    resultsformat=ResultsFormat(N=4, satellite_position=True, satellite_velocity=True),
)

# Open the 3-D viewer directly (non-blocking)
viewer(result, ephem=environment.ephemeris)

# Or export a portable .vizlog directory to view later:
#   python -m GenADCS.backends.shared.viewer view tumble.vizlog
results_to_vizlog(result, "tumble.vizlog", ephem=environment.ephemeris, overwrite=True)
```
