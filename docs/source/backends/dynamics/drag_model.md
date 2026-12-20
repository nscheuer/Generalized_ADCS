# Drag Model

Two aerodynamic models compute the drag force and torque on a faceted spacecraft geometry: the projected-area model, with a drag coefficient per panel, and the Sentman free-molecular model, which computes the coefficients from the gas and surface temperatures.

## Mathematical Model

Let $\mathbf{v}_{\text{rel}, b} = R_{b \leftarrow i}(\mathbf{q}) \mathbf{v}_{\text{rel}, i}$ be the spacecraft velocity relative to the local atmosphere in body coordinates, with speed $v = \|\mathbf{v}_{\text{rel}, b}\|_2$. For each panel $k$ with outward unit normal $\hat{\mathbf{n}}_{b,k}$, area $A_k$, drag coefficient $C_{d,k}$, and moment arm $\mathbf{r}_{b,k}$ from the center of mass, the incidence cosine is $c_k = \hat{\mathbf{n}}_{b,k} \cdot \mathbf{v}_{\text{rel}, b} / v$. Panels facing the flow ($c_k > 0$) experience a force:

$$
\mathbf{f}_{b,k} = -\frac{1}{2} \rho v A_k C_{d,k} c_k \mathbf{v}_{\text{rel}, b}
$$

The total inertial drag force and body-frame drag torque are:

$$
\mathbf{F}_i = R_{i \leftarrow b}(\mathbf{q}) \sum_{c_k > 0} \mathbf{f}_{b,k}, \qquad
\boldsymbol{\tau}_b = \sum_{c_k > 0} \mathbf{r}_{b,k} \times \mathbf{f}_{b,k}
$$

## Atmosphere Models

The density $\rho$ comes from `environment.atmosphere`. The compiled propagators in all three backends accept two models:

- `NRLMSISE00()`: the NRLMSISE-00 empirical model at the geodetic altitude, with F10.7 = F10.7A = 150 sfu and Ap = 4.
- `SMADAtmosphere()`: the tabulated profile from *Space Mission Analysis and Design* (Wertz and Larson, 3rd ed.), restored from GenADCS 0.2.2. It ignores the epoch.

For `SMADAtmosphere` the altitude is spherical, $h = \|\mathbf{r}_i\| - 6378.1363\ \text{km}$. With table nodes $(h_j, \rho_j)$, $j = 0 \dots n-1$:

$$
\rho(h) =
\begin{cases}
\rho_0, & h \le h_0, \\
\exp\!\left(\ln\rho_j + \dfrac{h - h_j}{h_{j+1} - h_j} \ln\dfrac{\rho_{j+1}}{\rho_j}\right), & h_j \le h < h_{j+1}, \\
\rho_{n-1} \exp\!\left(-\dfrac{h - h_{n-1}}{H}\right), \quad H = \dfrac{h_{n-1} - h_{n-2}}{\ln(\rho_{n-2} / \rho_{n-1})}, & h \ge h_{n-1}.
\end{cases}
$$

The default table has 25 nodes from 0 km (1.2 kg/m³) to 1000 km (2.86e-15 kg/m³), so $H \approx 179.3$ km above it. A custom table can be passed as `SMADAtmosphere(altitude_range=..., rho_range=...)` in km and kg/m³. It must be finite and strictly increasing in altitude, with positive densities that fall over the last interval.

```python
from GenADCS import Environment, SMADAtmosphere

env = Environment(atmosphere=SMADAtmosphere())
rho = env.atmosphere.interpolate(400.0)  # 3.29e-12 kg/m^3
```


## Atmospheric density and space weather

The density $\rho$ comes from `environment.atmosphere`, an `NRLMSISE00`
model (Picone et al., 2002). NRLMSISE-00 needs three indices: the previous
day's 10.7 cm solar flux F10.7, its centred 81-day mean F10.7A, and the daily
geomagnetic Ap. With no arguments the model uses F10.7 = F10.7A = 150 sfu and
Ap = 4, the NRLMSISE-00 reference case. To use the recorded indices for the
simulated date, give the model a `SpaceWeather` record:

```python
from GenADCS import NRLMSISE00, SpaceWeather

record = SpaceWeather.from_csv("SW-All.csv")  # or SpaceWeather.download()
atmosphere = NRLMSISE00(space_weather=record)
f107, f107a, ap = atmosphere.indices(epoch_jd)
```

`SpaceWeather` reads CelesTrak's `SW-All.csv` (or a trimmed copy with the
same column names) with the conventions of pymsis, which GenADCS 0.2.2 used:

| Index | Value for UTC day $d$ |
| --- | --- |
| F10.7 | `F10.7_OBS` of day $d-1$; a value $\le 0$ or $> 400$ sfu (a radio burst) is replaced by that day's `F10.7_OBS_CENTER81` |
| F10.7A | `F10.7_OBS_CENTER81` of day $d$ |
| Ap | `AP_AVG` of day $d$ |

The record starts on the file's second day and ends at the first day without
Ap; monthly predictions (`PRM`) are skipped and daily predictions are kept.
Each index steps at 00:00 UTC. The 3-hourly Ap history (storm-time mode) is
not used.

`NRLMSISE00(f107=..., f107a=..., ap=...)` pins single indices. Each index is
the pinned value if given, else the recorded value, else `FALLBACK_F107`,
`FALLBACK_F107A` or `FALLBACK_AP` (150, 150, 4). As in 0.2.2, a warning is
issued when unpinned indices are taken from outside the record, and another
when a day's F10.7 was interpolated, predicted or replaced by the 81-day mean
rather than observed (`SpaceWeather.estimated` flags those days, as pymsis
does). `NRLMSISE00.density`, `simulate` and `simulate_constellation` warn;
propagators called directly do not. Python, C++ and Rust parse the file and
look the indices up natively, also inside the compiled integration loops.
`NRLMSISE00.density_geodetic` takes explicit indices (default 150/150/4) and
ignores the model's settings, because a day of year does not fix the date.

`SpaceWeather.download()` keeps one copy of the file in the per-user GenADCS
directory (next to the viewer assets). It asks before downloading when run in
a terminal and raises `FileNotFoundError` otherwise; pass
`allow_download=True` to skip the question. The cached file is not refreshed
on its own; pass `refresh=True` to download the current record over it. Kp/Ap come from GFZ Potsdam (Matzka et al., 2021, CC BY 4.0) and
F10.7 from the Government of Canada (Tapping, 2013), compiled by CelesTrak.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.dynamics.drag_model.projected_area
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.dynamics.drag_model.sentman
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::dynamics

.. cpp:function:: V drag(const V &velocity, const Q &q, double density, const Eigen::MatrixXd &normals, const Eigen::VectorXd &areas, const Eigen::VectorXd &cd, const Eigen::MatrixXd &arms, bool torque)

   Compute projected-area aerodynamic drag force (inertial, [N]) or torque (body, [N m]).

.. cpp:function:: V sentman_drag(const V &velocity, const Q &q, double density, const Eigen::MatrixXd &normals, const Eigen::VectorXd &areas, const Eigen::MatrixXd &arms, const SentmanParameters &p, bool torque)

   Compute the Sentman aerodynamic force (inertial, [N]) or torque (body, [N m]). ``sentman_coefficients`` and ``sentman_face_forces`` return the per-panel coefficients and body-frame forces; ``validate_sentman_parameters`` throws ``std::invalid_argument`` for invalid parameters.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: pub fn projected_area_drag(relative_velocity_i: Vector3, q_b_from_i: Quaternion, density_kg_m3: f64, normals_b: &[Vector3], arms_b: Option<&[Vector3]>, areas_m2: &[f64], drag_coefficients: &[f64]) -> Result<(Vector3, Vector3), &'static str>

   Compute inertial-frame drag force [N] and body-frame drag torque [N m].

   :field relative_velocity_i: Spacecraft velocity relative to atmosphere in inertial coordinates [m/s].
   :field q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
   :field density_kg_m3: Atmospheric mass density [kg/m^3].
   :field normals_b: Unit outward panel normals in body coordinates.
   :field arms_b: Optional panel moment arms in body coordinates [m].
   :field areas_m2: Panel surface areas [m^2].
   :field drag_coefficients: Panel drag coefficients.

.. describe:: pub fn sentman_drag(relative_velocity_i: Vector3, q_b_from_i: Quaternion, density_kg_m3: f64, normals_b: &[Vector3], arms_b: Option<&[Vector3]>, areas_m2: &[f64], p: &SentmanParameters) -> Result<(Vector3, Vector3), &'static str>

   Compute the inertial-frame Sentman force [N] and body-frame torque [N m]. ``sentman_coefficients`` and ``sentman_face_forces`` return the per-panel coefficients and body-frame forces. The Rust backend evaluates erf and erfc with W. J. Cody's rational Chebyshev approximations, because ``f64::erf`` is not stable Rust.
```

:::

::::

## Sentman Free-Molecular Model

`SentmanDragForceModel` and `SentmanDragTorqueModel` restore GenADCS 0.2.2's Sentman drag. The projected-area model treats the air as a cold beam. In the thermosphere the molecules also have thermal motion, so panels the beam would shadow still feel some force, and a panel edge-on to the flow feels a shear. The model uses Sentman's (1961) one-sided flat-plate coefficients with diffuse re-emission, in the form of Moe & Moe (2005) and Doornbos (2012, chapter 3).

With the flow speed $v$, the gas temperature $T_\infty$, the wall temperature $T_w$, the energy accommodation coefficient $\alpha$ and the molecular mass $m$, the speed ratio and the re-emission speed ratio are

$$
S = \frac{v}{\sqrt{2 k T_\infty / m}}, \qquad
\frac{v_{re}}{v} = \sqrt{\tfrac{1}{2}\left[1 + \alpha\left(\frac{4 k T_w}{m v^2} - 1\right)\right]}.
$$

The re-emission speed ratio needs a positive, finite flow speed $v$: with a positive wall temperature it grows without bound as $v \to 0^+$, so `sentman_reemission_ratio` raises `ValueError` for zero, negative or non-finite speeds in all three backends. The aggregate force and coefficient paths still return zero force at rest.

For panel $k$, with $\hat{\mathbf{v}} = \mathbf{v}_{\text{rel}, b} / v$, $\gamma_k = \hat{\mathbf{n}}_{b,k} \cdot \hat{\mathbf{v}}$ and $\ell_k = \sqrt{1 - \gamma_k^2}$:

$$
P_k = \frac{e^{-\gamma_k^2 S^2}}{S}, \quad G = \frac{1}{2 S^2}, \quad Q = 1 + G, \quad Z_k = \operatorname{erfc}(-\gamma_k S) = 1 + \operatorname{erf}(\gamma_k S),
$$

$$
C_{D,k} = \frac{P_k}{\sqrt{\pi}} + \gamma_k Q Z_k + \frac{\gamma_k}{2}\frac{v_{re}}{v}\left(\sqrt{\pi}\gamma_k Z_k + P_k\right), \qquad
C_{L,k} = \ell_k G Z_k + \frac{\ell_k}{2}\frac{v_{re}}{v}\left(\sqrt{\pi}\gamma_k Z_k + P_k\right),
$$

$$
\mathbf{f}_{b,k} = \tfrac{1}{2}\rho v^2 A_k \left(-C_{D,k}\hat{\mathbf{v}} + C_{L,k}\frac{\gamma_k\hat{\mathbf{v}} - \hat{\mathbf{n}}_{b,k}}{\ell_k}\right).
$$

Where $\ell_k = 0$ the lift coefficient is also zero and the code divides by 1. The force and torque sum over all panels, with no clipping: a back face fades out smoothly as $Z_k \to 0$. The frames and the relative flow are those of the projected-area model, and the panel `cd` is ignored.

Limits: as $S \to \infty$ with $\alpha = 1$ and $T_w = 0$, the force equals the projected-area model with $C_d = 2$ on every panel. An edge-on panel keeps a drag coefficient $1/(S\sqrt{\pi})$, which grows as $\sqrt{T_\infty}$.

| Parameter | Default | Meaning |
|---|---|---|
| `gas_temperature` | 900 K | Free-stream gas temperature $T_\infty$ |
| `wall_temperature` | 300 K | Panel temperature $T_w$ |
| `accommodation` | 0.93 | Energy accommodation coefficient $\alpha$, in [0, 1] |
| `molecular_mass_amu` | 16 amu | Mean molecular mass $m$ (atomic oxygen) |

The constants are $k = 1.380649 \times 10^{-23}$ J/K and 1 amu $= 1.66053906660 \times 10^{-27}$ kg. The compiled propagators accept at most one drag force model and one drag torque model; a Sentman force and torque pair must share its parameters.

```python
from GenADCS import DynamicsConfig
from GenADCS.backends.python.dynamics import SentmanDragForceModel, SentmanDragTorqueModel

dynamics = DynamicsConfig(forces=[SentmanDragForceModel(geometry, gas_temperature=1000.0)],
                          torques=[SentmanDragTorqueModel(geometry, gas_temperature=1000.0)])
```

## Assumptions and limitations

- Panels do not shade each other. Every panel facing the flow contributes its whole area, even if another part of the spacecraft blocks it.
- Panels are one-sided flat plates. In the projected-area model a panel facing away from the flow ($c_k \le 0$) feels no force. Model a two-sided plate as two panels.
- The projected-area force is along the relative flow only, with no lift or shear. The Sentman model below adds both.
- The atmosphere co-rotates with the Earth. There are no winds.

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Projected Area <../python_reference/dynamics/drag_model/projected_area>
Sentman <../python_reference/dynamics/drag_model/sentman>
```

<!-- Python module pages: generated end -->
