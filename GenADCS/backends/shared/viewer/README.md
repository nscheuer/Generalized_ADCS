# Godot orbit viewer

With the project environment active, run the OBC example from the repository root.

```bash
python GenADCS/examples/hardware/OBC_subsystem/example_obc_godot.py
```

In Python, import the viewer with `from GenADCS.backends.shared.viewer import viewer`.
Pass a `SimulationResult` to `viewer(result)` to launch it in the background.
Use `viewer(result, block=True)` to wait until the window closes.
The viewer removes its temporary vizlog after playback. To keep a copy, use
`results_to_vizlog(result, "run.vizlog")` from the same module.
In an interactive terminal the viewer asks before downloading missing 2K
and 8K planet maps. The Python entry point checks for these maps before launch.
If you decline, the viewer uses built-in
colors and any maps already cached.

The HUD's `model:` menu switches between the simulation model, a box, and seven
optional spacecraft from [NASA 3D Resources](https://science.nasa.gov/3d-resources/):
CloudSat (C), generic 1 RU and 2 RU CubeSats, ICECube, MiRaTa, ICESat-2, and MMS (B).
Selecting an uncached NASA model in the HUD can trigger a download without a terminal
prompt. The files are cached under `spacecraft_models` with the other assets.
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
