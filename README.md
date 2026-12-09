<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/nscheuer/Generalized_ADCS/main/assets/logo-dark.png">
    <img src="https://raw.githubusercontent.com/nscheuer/Generalized_ADCS/main/assets/logo-light.png" width="180" alt="Gen ADCS logo: a damped oscillation settling into a straight line that ends at a small satellite.">
  </picture>
</p>

<h1 align="center">Generalized ADCS</h1>

<p align="center">
  <a href="https://nscheuer.github.io/Generalized_ADCS/">Documentation</a> &nbsp;|&nbsp;
  <a href="https://nscheuer.github.io/Generalized_ADCS/installation/index.html">Install</a> &nbsp;|&nbsp;
  <a href="https://github.com/nscheuer/Generalized_ADCS/tree/main/GenADCS/examples">Examples</a> &nbsp;|&nbsp;
  <a href="https://github.com/nscheuer/Generalized_ADCS/tree/main/benchmarks">Benchmarks</a> &nbsp;|&nbsp;
  <a href="https://nscheuer.github.io/Generalized_ADCS/papers/index.html">Papers</a> &nbsp;|&nbsp;
  <a href="https://github.com/nscheuer/Generalized_ADCS/discussions">Discussions</a>
</p>

<p align="center">
  <a href="https://github.com/nscheuer/Generalized_ADCS/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/nscheuer/Generalized_ADCS/ci.yml?branch=main&style=flat-square&label=tests&color=0066cc" alt="Tests on the Python, C++ and Rust backends"></a>
  <a href="https://github.com/nscheuer/Generalized_ADCS/actions/workflows/coverage.yml"><img src="https://raw.githubusercontent.com/nscheuer/Generalized_ADCS/badges/coverage.svg" alt="Test coverage of the Python code"></a>
  <a href="https://github.com/nscheuer/Generalized_ADCS/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-0066cc?style=flat-square" alt="MIT license"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/nscheuer/Generalized_ADCS/main/assets/reaction-wheels.gif" width="880" alt="The GenADCS 3-D viewer: a spacecraft above Earth turns on its reaction wheels and starts Sun pointing, with its sensors' fields of view drawn around it and the mission timeline running along the bottom.">
</p>

**GenADCS** is an open-source simulator for spacecraft attitude determination and control (ADCS). It models the spacecraft, its orbit and environment, its sensors and actuators, and the estimators, controllers and mission logic that run on board. You build a simulation once in Python and run it on a Python, C++ or Rust backend. It is made for research, teaching and flight-software development.

## Start here

<table>
  <tr>
    <td><a href="https://nscheuer.github.io/Generalized_ADCS/installation/index.html"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/nscheuer/Generalized_ADCS/main/assets/tile-installation-dark.svg"><img src="https://raw.githubusercontent.com/nscheuer/Generalized_ADCS/main/assets/tile-installation-light.svg" width="400" alt="Installation: set up a checkout and build the backends"></picture></a></td>
    <td><a href="https://nscheuer.github.io/Generalized_ADCS/learning_genadcs/index.html"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/nscheuer/Generalized_ADCS/main/assets/tile-learning-genadcs-dark.svg"><img src="https://raw.githubusercontent.com/nscheuer/Generalized_ADCS/main/assets/tile-learning-genadcs-light.svg" width="400" alt="Learning GenADCS: how the package fits together"></picture></a></td>
  </tr>
  <tr>
    <td><a href="https://nscheuer.github.io/Generalized_ADCS/learning_adcs/index.html"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/nscheuer/Generalized_ADCS/main/assets/tile-learning-adcs-dark.svg"><img src="https://raw.githubusercontent.com/nscheuer/Generalized_ADCS/main/assets/tile-learning-adcs-light.svg" width="400" alt="Learning ADCS: a course in spacecraft ADCS"></picture></a></td>
    <td><a href="https://nscheuer.github.io/Generalized_ADCS/backends/index.html"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/nscheuer/Generalized_ADCS/main/assets/tile-api-dark.svg"><img src="https://raw.githubusercontent.com/nscheuer/Generalized_ADCS/main/assets/tile-api-light.svg" width="400" alt="API Reference: Python, C++ and Rust, side by side"></picture></a></td>
  </tr>
</table>

## Benchmarks

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/nscheuer/Generalized_ADCS/main/assets/poster-dark.svg">
    <img src="https://raw.githubusercontent.com/nscheuer/Generalized_ADCS/main/assets/poster-light.svg" width="880" alt="Generalized ADCS 3.0, a Python-compatible ADCS mission simulator. Simulation steps per second for attitude plus orbit, slowest to fastest: Generalized ADCS 2.x 769, 3.0 Python 49,882 (65 times 2.x), Basilisk 68,546, 3.0 C++ 638,387 (830 times 2.x), 3.0 Rust 1,195,970 (1,555 times 2.x).">
  </picture>
</p>

<!-- benchmarks:start -->
<!-- Generated by benchmarks/make_charts.py from benchmarks/results/results.json; do not edit by hand. -->

| Tool | Attitude + orbit [steps/s] | Orbit only [steps/s] | Position error, 1 orbit [m] | Attitude error, 1 orbit [deg] |
|:--|:-:|:-:|:-:|:-:|
| **Generalized ADCS 3.0 · Rust** | **1,195,970** | **1,192,751** | **2.08e-07** | **1.1e-08** |
| **Generalized ADCS 3.0 · C++** | **638,387** | **634,512** | **2.04e-07** | **1.1e-08** |
| **Generalized ADCS 3.0 · Python (Numba)** | **49,882** | **92,275** | **2.04e-07** | **1.1e-08** |
| Generalized ADCS 2.x | 769 | 8,355 | 2.22e-04 | 9.4e-11 |
| Basilisk | 68,546 | 80,377 | 2.09e-07 | 1.0e-08 |
| Orekit | — | 354,683 | 2.00e-07 | — |

<!-- benchmarks:end -->

Every tool runs the same scenario on the same machine. The scenario, method and reproduction scripts are in [`benchmarks/`](https://github.com/nscheuer/Generalized_ADCS/tree/main/benchmarks).

## What you can do with Generalized ADCS

<table>
  <tr>
    <td width="50%" valign="top">
      <b>Run one model on three backends</b><br>
      Configure a spacecraft once and run it on the Python (Numba), C++ or Rust backend by changing one argument to <code>simulate()</code>.<br>
      <a href="https://nscheuer.github.io/Generalized_ADCS/learning_genadcs/index.html">Learning GenADCS</a> · <a href="https://github.com/nscheuer/Generalized_ADCS/blob/main/GenADCS/examples/benchmarks/single_import_backend_switch.py">Example</a>
    </td>
    <td width="50%" valign="top">
      <b>Model sensors and actuators</b><br>
      Gyroscopes, magnetometers, accelerometers, star trackers, coarse and fine Sun sensors, Earth sensors and GNSS; reaction wheels and magnetorquers; noise for each sensor and bias models for every sensor but the star tracker.<br>
      <a href="https://nscheuer.github.io/Generalized_ADCS/backends/hardware/index.html">Hardware API</a> · <a href="https://github.com/nscheuer/Generalized_ADCS/blob/main/GenADCS/examples/plotting/sensors/flagship_leo_all_sensors.py">Example</a>
    </td>
  </tr>
  <tr>
    <td valign="top">
      <b>Simulate the space environment</b><br>
      IGRF-14, WMM and CHAOS-8 magnetic fields, NRLMSISE-00 atmosphere (fixed or recorded space-weather indices), DE421 ephemeris, J2–J6 gravity, and drag, solar radiation pressure, gravity gradient, residual dipole and lunisolar perturbations.<br>
      <a href="https://nscheuer.github.io/Generalized_ADCS/backends/dynamics/index.html">Dynamics API</a> · <a href="https://github.com/nscheuer/Generalized_ADCS/blob/main/GenADCS/examples/plotting/ephemeris/srp_torque.py">Example</a>
    </td>
    <td valign="top">
      <b>Design attitude controllers</b><br>
      B-dot and B-cross detumbling, Lovera, Wisniewski and MagSpin magnetic control, and a modular controller built from MRP feedback, L2 or L∞ allocation and Hogan–Schaub momentum desaturation.<br>
      <a href="https://nscheuer.github.io/Generalized_ADCS/backends/hardware/controllers/index.html">Controllers API</a> · <a href="https://github.com/nscheuer/Generalized_ADCS/blob/main/GenADCS/examples/hardware/ADCS_subsystem/controllers/example_4rw_linf_desat.py">Example</a>
    </td>
  </tr>
  <tr>
    <td valign="top">
      <b>Estimate attitude</b><br>
      EKF, MEKF, sequential UKF, sequential square-root UKF and batched UKF, with augmented variants that also estimate sensor bias, residual dipole, external torque or inertia.<br>
      <a href="https://nscheuer.github.io/Generalized_ADCS/backends/hardware/estimator.html">Estimator API</a> · <a href="https://github.com/nscheuer/Generalized_ADCS/blob/main/GenADCS/examples/hardware/ADCS_subsystem/estimator/example_augmented_mekf_sensor_bias.py">Example</a>
    </td>
    <td valign="top">
      <b>Run a mission</b><br>
      On-board-computer and ADCS state machines with mode timelines, telecommands and FDIR monitors, from deployment and detumbling to pointing.<br>
      <a href="https://nscheuer.github.io/Generalized_ADCS/backends/hardware/state_machine.html">State machine API</a> · <a href="https://github.com/nscheuer/Generalized_ADCS/blob/main/GenADCS/examples/hardware/OBC_subsystem/example_obc_state_machine.py">Example</a>
    </td>
  </tr>
  <tr>
    <td valign="top">
      <b>Visualize the results</b><br>
      Plot attitude, rates, sensors, environment, torques, wheel momentum, estimator diagnostics and modes, or replay a run in the 3-D Godot viewer and render it to video.<br>
      <a href="https://nscheuer.github.io/Generalized_ADCS/backends/helpers/index.html">Helpers API</a> · <a href="https://github.com/nscheuer/Generalized_ADCS/blob/main/GenADCS/examples/hardware/OBC_subsystem/example_obc_godot.py">Example</a>
    </td>
    <td valign="top">
      <b>Add your own models</b><br>
      Subclass the controller, goal, sensor or estimator base classes to try your own methods. Conformance and differential tests check that the C++ and Rust backends match Python.<br>
      <a href="https://nscheuer.github.io/Generalized_ADCS/contributing/index.html">Contributing</a> · <a href="https://github.com/nscheuer/Generalized_ADCS/tree/main/GenADCS/tests">Tests</a>
    </td>
  </tr>
</table>

<details>
<summary><b>What runs on the C++ and Rust backends</b></summary>

| Area | Included | In C++ and Rust |
|---|---|:-:|
| **Sensors** | gyroscope, magnetometer, accelerometer, star tracker, coarse and fine sun sensors, fine Earth sensor, GNSS | ✅ |
| **Actuators** | reaction wheels, magnetorquers | ✅ |
| **Estimators** | EKF, MEKF, sequential UKF, sequential square-root UKF, batched UKF | ✅ |
| **Environment** | IGRF-14, WMM and CHAOS-8 magnetic fields, NRLMSISE-00 atmosphere (fixed or recorded space-weather indices), DE421 ephemeris, J2&ndash;J6 gravity | ✅ |
| **Forces and torques** | zonal gravity, drag, solar radiation pressure, lunisolar third-body, gravity gradient, residual dipole | ✅ |
| **Propagation** | coupled RK4 and DOP853, Keplerian orbit | ✅ |
| **Bias** | fixed, linear-drift, random-walk and scale-factor bias, per sensor | ✅ |
| **Noise** | white, Gauss-Markov, flicker, quantization and uniform noise | Rust; Gaussian only in C++ |
| **Control** | B-dot, B-cross, modular feedback + feedforward + allocation, momentum desaturation | ✅ |
| **Goals** | Sun, nadir, zenith, velocity, along- and cross-track, quaternion, vector, two-vector, angular rate | ✅ |
| **Mission logic** | ADCS and on-board-computer state machines, mode timelines, telecommands, FDIR monitors | ✅ |

</details>

## Research

Generalized ADCS is based on the PhD research of **Patrick McKeen** ([dissertation](https://dspace.mit.edu/handle/1721.1/158874), [code](https://github.com/patrickmckeen/PhD_Dissertation_Code)) and is described in papers at SmallSat Europe 2026 and the 40th Annual Small Satellite Conference. See the [papers page](https://nscheuer.github.io/Generalized_ADCS/papers/index.html) for the papers and posters, and the [citations page](https://nscheuer.github.io/Generalized_ADCS/contributing/citations.html) for the sources behind the package's algorithms and models.

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{mckeen2026modular,
  title     = {A Modular Open-Source ADCS Framework for Small Satellite Development and Testing},
  author    = {McKeen, Patrick and Scheuer, Niclas Bennet Darith and Cahoy, Kerri},
  booktitle = {SmallSat Europe 2026},
  year      = {2026},
  address   = {Amsterdam, Netherlands},
  url       = {https://smallsateurope.com/paper/a-modular-open-source-adcs-framework-for-small-satellite-development-and-testing/},
}

@inproceedings{mckeen2026generalized,
  title     = {Generalized Attitude Control for Small Spacecraft},
  author    = {McKeen, Patrick and Scheuer, Niclas and Cahoy, Kerri},
  booktitle = {Proceedings of the 40th Annual Small Satellite Conference},
  number    = {SSC26-P2-54},
  year      = {2026},
  address   = {Salt Lake City, UT},
  url       = {https://digitalcommons.usu.edu/smallsat/2026/all2026/253/},
}

@inproceedings{mckeen2026feasibility,
  title     = {A Feasibility-Aware Attitude Trajectory Planner for Small Satellites},
  author    = {McKeen, Patrick and Scheuer, Niclas and Cahoy, Kerri},
  booktitle = {Proceedings of the 40th Annual Small Satellite Conference},
  year      = {2026},
  address   = {Salt Lake City, UT},
  url       = {https://digitalcommons.usu.edu/smallsat/2026/all2026/227/},
}
```

</details>

<p>
  <a href="https://aeroastro.mit.edu/starlab/"><img src="https://raw.githubusercontent.com/nscheuer/Generalized_ADCS/main/docs/source/_static/starlab_logo.svg" alt="MIT STARLab logo" height="72"></a>
  &nbsp;&nbsp;
  <a href="https://aeroastro.mit.edu/small-satellite-collaborative/"><img src="https://raw.githubusercontent.com/nscheuer/Generalized_ADCS/main/docs/source/_static/ssc_logo.png" alt="MIT Small Satellite Collaborative logo" height="72"></a>
</p>

## Contributing

See the [contributing guide](https://nscheuer.github.io/Generalized_ADCS/contributing/index.html) and [CONTRIBUTING.md](https://github.com/nscheuer/Generalized_ADCS/blob/main/CONTRIBUTING.md). Questions go to [Discussions](https://github.com/nscheuer/Generalized_ADCS/discussions) and bugs to [Issues](https://github.com/nscheuer/Generalized_ADCS/issues). [Code of Conduct](https://github.com/nscheuer/Generalized_ADCS/blob/main/CODE_OF_CONDUCT.md) &middot; [Maintainers](https://github.com/nscheuer/Generalized_ADCS/blob/main/MAINTAINERS.md).

## License

Generalized ADCS was created by **Niclas Scheuer**, **Patrick McKeen** and **William Goldman**, and is released under the [MIT License](https://github.com/nscheuer/Generalized_ADCS/blob/main/LICENSE).

<sub>Generalized ADCS and its results are provided for research and development only. They do not guarantee mission success, flight readiness or performance in any application. Validate all software, models and results independently before use.</sub>
