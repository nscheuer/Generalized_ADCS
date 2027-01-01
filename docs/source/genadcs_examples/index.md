# GenADCS Examples

A logical series of fourteen runnable examples, from a bare spacecraft to a
full-fidelity one-orbit mission, a Monte Carlo study and a constellation.
Each example adds one idea to the previous one, and every script runs on the
native backends first: C++ (`C`) or Rust, with `Python` available as a debug
extra. Run any script from the repository root, with an optional backend
positional argument, `--show` to display the figure, or `--save DIR` to
write it as a PNG:

```console
$ python GenADCS/examples/genadcs_examples/05_pointing_reaction_wheels.py C --save out
```

The series is ordered so that you can stop at any point and still have a
complete, self-contained simulation:

1. **Geometry, orbit and sensors** -- 01 builds a 3U with panels, 02 puts it
   in a J2 orbit in a DE421 / IGRF14 environment, 03 fits it with a
   magnetometer and a gyroscope.
2. **Control** -- 04 detumbles with magnetorquers, 05 points with reaction
   wheels, 06 tracks a geographic coordinate with 3 magnetorquers + 1 wheel,
   07 adds a 4-wheel pyramid with desaturation, and 08 estimates attitude
   with an MEKF instead of using truth.
3. **Mission logic** -- 09 sequences the ADCS (detumble, then nadir), 10
   adds an OBC state machine with FDIR and telecommands, and 11 combines
   everything in one full orbit.
4. **Ensembles** -- 12 runs a single-satellite Monte Carlo, 13 propagates a
   homogeneous 3-satellite constellation in three planes, and 14 randomizes
   a two-satellite constellation with a separate MC configuration per
   satellite.

```{toctree}
:maxdepth: 1

01_satellite_geometry
02_orbit_and_environment
03_sensors
04_detumble_magnetorquers
05_pointing_reaction_wheels
06_coordinate_tracking
07_desaturation_and_allocators
08_estimator_mekf
09_adcs_state_machine
10_obc_state_machine
11_full_fidelity_mission
12_monte_carlo_single
13_constellation
14_monte_carlo_constellation
```
