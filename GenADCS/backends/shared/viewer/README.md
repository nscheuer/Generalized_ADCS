# Godot orbit viewer

Run the example with the repository venv:

```bash
.venv/bin/python debug/debug_helpers/debug_animations/debug_orbit_godot_simulation.py
```

Python callers can pass a `RunResults` or `SimulationResults` to
`ADCS.helpers.animations.animate_orbit_godot(results=...)`, or the three
histories accepted by the Panda3D entry point. `output=` keeps the generated
vizlog; otherwise it is deleted after the window closes. Low graphics is the
default. On first run with missing planet textures, the viewer asks in the
terminal whether to download 2K maps and then optional 8K maps. The Godot
window displays a notice to check the terminal while those prompts are active.
Downloads use `AssetManager`; declining leaves the viewer running with built-in
colors and any maps already cached.

The HUD's `model:` menu switches between the simulation model, a box, and seven
optional spacecraft from [NASA 3D Resources](https://science.nasa.gov/3d-resources/):
CloudSat (C), generic 1 RU and 2 RU CubeSats, ICECube, MiRaTa, ICESat-2, and MMS (B).
NASA models download only when selected, after a terminal y/n prompt, and are
cached under `spacecraft_models` alongside the other visualization assets.
Their NASA GLBs use Draco mesh compression, so the viewer creates a separate
Godot-compatible copy after download; the original file is kept unchanged.
NASA requests attribution; see each linked NASA 3D Resources model page for
the credited contributor.

The Python playback server uses the bundled DE421 ephemeris. Logged rows carry
Earth, Sun, Moon, and planet states during the simulation. After the final row,
the viewer requests celestial positions and orientations at the timeline time;
the satellite remains at its final state while Earth, the Moon, Sun, and planets
continue moving and rotating. DE421 queries are available only within the
kernel's date range. Direct Godot `--log` playback displays the logged states
without the Python ephemeris service.

Godot 4.7.2 is fetched from its official release for the detected operating
system when the viewer is first launched. `AssetManager` asks before
downloading. The binary lives in `godot/4.7.2` under the viewer root.
Set `GENADCS_VIEWER_DIR` to choose the root. Choose a different executable with `binary=` or `ADCS_VIEWER_BIN`.
The root defaults to `genADCS/viewer` under `$XDG_DATA_HOME` or `~/.local/share`
on Linux, `~/Library/Application Support` on macOS, and `%LOCALAPPDATA%` on Windows. Under WSL,
viewer assets and the copied Godot project use Windows LocalAppData so a Windows
Godot executable can read them directly.
On macOS, the full `Godot.app` bundle is extracted so its code signature and
resources remain intact; an older executable-only cache is replaced on the
next launch.

Optional textures and atmosphere data are placed under
`viewer_assets` under the viewer root unless `ADCS_VIZ_CACHE` overrides it. The bundled Godot project
is copied to the per-user cache on launch so its import files stay writable.
Prepare optional assets explicitly with:

```bash
python -m GenADCS.backends.shared.viewer.assets list
python -m GenADCS.backends.shared.viewer.assets fetch bmng_topo_bathy_200407
python -m GenADCS.backends.shared.viewer.assets fetch-planets --lod 2k
python -m GenADCS.backends.shared.viewer.assets fetch-planets --lod 8k
python -m GenADCS.backends.shared.viewer.assets build
```

Each missing raw asset is resolved through `AssetManager`, which asks before
downloading. Scene assets are optional: without them the viewer uses flat
colors and procedural stars. Spacecraft models use a `.viz.json` sidecar whose
LOD entries reference `.glb` files. When a vizlog is written, those files are
copied into `assets/models/` and `scene.json` uses paths relative to the
vizlog, so the log remains usable after moving it to another machine.

Planet maps, including Earth's day, night, cloud, normal, and specular maps, are stored
in the `planet_textures` directory under the asset root. Low graphics uses 2K maps,
high graphics switches to the locally available 8K maps when a body's projected
radius is at least 128 pixels. Solar System Scope offers Venus at 4K and Uranus
and Neptune at 2K, so those use the closest available resolution.

The Earth atmosphere is enabled without an asset download. It uses exponential
Rayleigh and Mie density, scattering, and aerial perspective following NVIDIA's
GPU Gems 2 atmospheric scattering chapter. If locally built atmosphere tables
are present, the viewer uses their higher accuracy transmittance and multiple
scattering data instead.
