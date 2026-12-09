# Drag Model

The projected-area aerodynamic drag model computes the atmospheric drag force and torque on a faceted spacecraft geometry.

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
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::dynamics

.. cpp:function:: V drag(const V &velocity, const Q &q, double density, const Eigen::MatrixXd &normals, const Eigen::VectorXd &areas, const Eigen::VectorXd &cd, const Eigen::MatrixXd &arms, bool torque)

   Compute projected-area aerodynamic drag force (inertial, [N]) or torque (body, [N m]).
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
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Projected Area <../python_reference/dynamics/drag_model/projected_area>
```

<!-- Python module pages: generated end -->
