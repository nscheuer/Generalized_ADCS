# Examples

Every example is a script in
[`GenADCS/examples/`](https://github.com/nscheuer/Generalized_ADCS/tree/main/GenADCS/examples).
Run them from the repository root, for example:

```console
$ python GenADCS/examples/hardware/ADCS_subsystem/controllers/example_bdot.py
```

Most examples pick their backend with a variable near the top of the file
(`backend`, `backed` or `BACKEND`); change it to `"cpp"` or `"rust"` to run
natively. The Learning GenADCS scripts take the backend as an argument instead.

## Learning GenADCS

`GenADCS/examples/learning_genadcs/`, the scripts behind this section:

| Script | Shows |
|---|---|
| `quickstart.py` | the smallest complete simulation ({doc}`index`) |
| `build_satellite.py` | sensors, magnetorquers, an MEKF and B-dot detumbling ({doc}`building_a_satellite`) |
| `state_machines.py` | OBC and ADCS modes, telecommands, ground passes and FDIR ({doc}`state_machines`) |
| `solvers.py` | coupled RK4, coupled DOP853 and split propagation compared ({doc}`solvers_and_propagators`) |
| `plotting.py` | plots, HDF5 results and viewer logs ({doc}`plotting_and_viewer`) |

## Getting started

| Script | Shows |
|---|---|
| `quickstart.py` | a tumbling 12 kg spacecraft with J2, switching backends with one variable |
| `benchmarks/single_import_backend_switch.py` | one model run on all three backends, with timings |
| `benchmarks/compare_native_backends.py` | C++ against Rust on the full `simulate()` |

## Controllers

`hardware/ADCS_subsystem/controllers/`

| Script | Shows |
|---|---|
| `example_bdot.py` | B-dot magnetic detumbling |
| `example_bcross.py` | B-cross magnetic detumbling |
| `example_magspin.py` | magnetic spin-up toward the Sun |
| `example_lovera.py` | Lovera magnetic-only pointing |
| `example_wisniewski.py` | Wisniewski magnetic-only pointing |
| `example_mrp_l2_nadir.py` | reaction-wheel nadir pointing: MRP feedback, L2 allocation |
| `example_4rw_linf_desat.py` | four-wheel pyramid with L∞ allocation and momentum dumping |
| `example_mode_switching_attitude.py` | detumble, then Sun pointing, then nadir, on an ADCS timeline |

## Estimators

`hardware/ADCS_subsystem/estimator/`

| Script | Shows |
|---|---|
| `example_ekf.py`, `example_mekf.py`, `example_ukf.py`, `example_srukf.py`, `example_bukf.py` | attitude estimation with each filter |
| `example_cubesat_*.py` | the same filters on a CubeSat sensor suite |
| `example_augmented_{mekf,ukf,srukf}_*.py` | estimating sensor bias, inertia, residual dipole or an external torque along with the attitude |

## Mission operations

`hardware/OBC_subsystem/`

| Script | Shows |
|---|---|
| `example_obc_state_machine.py` | a two-day mission: checkout, detumble, Sun pointing, imaging, downlink, FDIR |
| `example_obc_godot.py` | a one-day mission replayed in the 3-D viewer |

## Results and plotting

| Folder | Shows |
|---|---|
| `input_output/` | saving results to HDF5 and loading them back, per backend |
| `plotting/attitude/` | quaternions, Euler angles, MRPs, Rodrigues parameters, torque |
| `plotting/rate/` | body and inertial rates |
| `plotting/position/` | altitude, ground track, position, velocity, force |
| `plotting/ephemeris/` | Sun and Earth vectors, eclipse, J2, lunisolar, SRP and gravity-gradient |
| `plotting/atmosphere/` | density, relative wind, aerodynamic force and torque |
| `plotting/magnetic_field/` | field vector and magnitude, magnetic torque |
| `plotting/sensors/` | every sensor's clean and measured signal |
| `plotting/estimators/` | knowledge error, covariances, innovations, NEES and NIS, Kalman gain |
