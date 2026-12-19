# Orbital Propagators

Orbital propagators advance the inertial position $\mathbf{r} \in \mathbb{R}^3$ and velocity $\mathbf{v} \in \mathbb{R}^3$ under two-body Keplerian motion or from a two-line element set with SGP4/SDP4.

## Mathematical Model

Under two-body Keplerian motion with gravitational parameter $\mu$:

$$\ddot{\mathbf{r}} = -\frac{\mu}{\|\mathbf{r}\|^3}\mathbf{r}.$$

Using the universal variable $\chi$ and Stumpff functions $C(z), S(z)$ with $z = \alpha \chi^2$ and $\alpha = \frac{2}{\|\mathbf{r}_0\|} - \frac{\|\mathbf{v}_0\|^2}{\mu}$, Kepler's equation is solved via Newton-Raphson iteration, and Lagrange $f, g, \dot{f}, \dot{g}$ coefficients advance $(\mathbf{r}_0, \mathbf{v}_0) \mapsto (\mathbf{r}, \mathbf{v})$.

## SGP4/SDP4

`SGP4OrbitalPropagator(dt, tle=None, *, bstar=None, fit_iterations=20, fit_tol_m=20.0)`
evaluates the SGP4 model of a two-line element set (TLE). All three backends
run their own port of the reference code of Vallado et al. (2006), with WGS-72
constants and the improved operation mode. Element sets with a period of
225 minutes or more use the deep-space SDP4 terms (lunar-solar periodics and
the 12 h and 24 h resonances).

- **Time.** At each step and RK4 midpoint, SGP4 uses the elapsed seconds $t$
  and the initial UTC Julian date separately,
  $t_\text{since} = (\mathrm{JD}_0 - \mathrm{JD}_\text{epoch})\cdot 1440 + t/60$
  minutes. The frame rotation and the public `julian_date` use a single
  floating-point date. Near modern epochs, adjacent dates are about
  40 microseconds apart. A 10-microsecond step can therefore change the
  position while leaving the displayed date unchanged.
- **Chaining steps.** `step()` stores the fractional seconds lost to date
  rounding on the returned orbit. Pass that state directly to `step()`,
  `integrate()` or `simulate()` with an SGP4 orbit to keep them. A new run
  still starts at zero elapsed seconds. SGP4 evaluates the first row and
  subsequent stages at the full orbit time. When fitting a new TLE,
  `fit_residual_m` measures the position error at that same time.
  For example, 1,000 steps of
  10 microseconds advance the orbit by 0.01 seconds. Each state carries its
  own time, so calls on different states can be interleaved. Changing
  `julian_date` or rebuilding a state from that date alone starts at the
  supplied date. `integrate()` returns times relative to its input state.
- **Frame.** SGP4 returns TEME. Position and velocity are rotated to GCRF with
  the package's IAU-76/80 model at TT (`teme_to_gcrf_matrix`). TEME is
  quasi-inertial, so velocity needs no transport term. This agrees with
  Skyfield's IAU 2000A path to about 0.17 arcsec (about 6 m at LEO radius).
- **Initial state.** The orbit of the first row is SGP4 at the initial epoch.
  It replaces the state's orbit, which therefore only sets the epoch when a
  TLE is given.
- **TLE fit.** Without `tle`, a TLE is fitted to the initial orbital state, as
  GenADCS 0.2.2 did: a fixed-point iteration on equinoctial elements, each
  pass rounded to TLE precision, uses TEME for both the target and the
  SGP4 trial states. After reaching `fit_tol_m` in position it tries one
  final correction for mean-element accuracy, within `fit_iterations`.
  It keeps the smallest position residual. A failed later correction
  cannot erase a valid fit. A failed first trial raises an error.
  TLE angles carry $10^{-4}$ degrees, so a
  warning is issued only when the residual exceeds
  $\max(\texttt{fit\_tol\_m}, |\mathbf{r}|\,10^{-4}\,\text{deg})$ (about 12 m in
  LEO, 74 m at GEO). After the fit, `tle`, `bstar`, `fit_residual_m` and
  `fit_passes` describe it. `fit_tle(orbit, bstar)` runs the same fit
  without a simulation.
- **B\*.** A fitted TLE uses `bstar`, or, when the dynamics hold a
  `ProjectedAreaDragForceModel` or a `ProjectedAreaDragTorqueModel` (as in
  0.2.2, a drag torque alone is enough), the isotropic attitude average of
  the panel drag areas,
  $B^* = \tfrac12\rho_0\,\tfrac14\sum_i C_{D,i}A_i / m$ with
  $\rho_0 = 0.15696615\ \mathrm{kg\,m^{-2}\,ER^{-1}}$ (`average_bstar`).
  With neither, B\* is 0 and a warning says SGP4 then models no decay.
  Standalone `integrate` and `step` have no satellite mass, so they use
  `bstar` or 0 with a warning.
- **Solver and forces.** SGP4 runs on the split `Solver` with
  `RK4AttitudePropagator` or `ReferenceAttitudePropagator`; `CoupledSolver`
  has no orbital-propagator slot. SGP4 has its own WGS-72 $J_2$-$J_4$ gravity
  and B\* drag. Additional zonal, SRP and third-body forces raise
  `ValueError`. The [split solver opt-in](../solver/solver.md) lets RK4
  apply thruster torque while omitting the thrust force from the orbit.
  A projected-area drag model can supply B\* for a fit. Torque models
  are unaffected. Standalone `integrate` and `step`
  apply the same rule to `dynamics.forces` (thrusters are on the satellite,
  which they do not receive).
- **Errors.** The reference error codes raise `ValueError`
  ("SGP4 error 6: satellite has decayed", and codes 1-4 for eccentricity,
  mean motion and semi-latus rectum out of range).

`OrbitalState.from_tle(line1, line2, julian_date=None)` samples a TLE at its
epoch (or at `julian_date`) in GCRF, and `OrbitalState.to_tle()` formats the
osculating elements as an approximate TLE with B\* = 0 (not an SGP4 fit).

```python
propagator = SGP4OrbitalPropagator(10.0, (line1, line2))
solver = Solver(orbital=OrbitalSolver(propagator),
                attitude=AttitudeSolver(RK4AttitudePropagator(10.0)), tf=5400.0)
```

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.propagation.orbital_propagators.keplerian_orbital_propagator
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.propagation.orbital_propagators.sgp4_orbital_propagator
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::propagation

.. cpp:function:: Eigen::Vector3d keplerian_position_velocity_step(const Eigen::Vector3d &position, const Eigen::Vector3d &velocity, double mu, double dt, Eigen::Vector3d &next_velocity)

   Advance inertial position and velocity by one Keplerian universal-variable step.

.. cpp:class:: KeplerianOrbitPropagator

   Two-body Keplerian orbital propagator using universal variables.

.. cpp:function:: Sgp4Record sgp4_init(const Sgp4Elements &elements)

   Initialise an SGP4/SDP4 record (WGS-72, improved mode).

.. cpp:function:: int sgp4_teme(const Sgp4Record &record, double tsince, Eigen::Vector3d &r_km, Eigen::Vector3d &v_km_s)

   Evaluate SGP4 at ``tsince`` minutes from epoch in TEME; returns the reference error code.

.. cpp:function:: int sgp4_gcrf(const Sgp4Record &record, double jd_utc, Eigen::Vector3d &position_m, Eigen::Vector3d &velocity_m_s)

   Evaluate SGP4 at a UTC Julian date in GCRF metres and metres per second.

.. cpp:class:: SGP4OrbitPropagator

   SGP4 orbit propagator over packed states, evaluated at absolute time.

.. cpp:function:: TleElements parse_tle(const std::string &line1, const std::string &line2, bool verify_checksum = true)

   Parse two TLE lines.

.. cpp:function:: TleFit fit_tle(const Eigen::Vector3d &position, const Eigen::Vector3d &velocity, double julian_date, double bstar = 0.0, int fit_iterations = 20, double fit_tol_m = 20.0, double mu = kTleEarthMu)

   Fit SGP4 mean elements to a GCRF state at its epoch.

.. cpp:function:: double average_bstar(const Eigen::VectorXd &areas, const Eigen::VectorXd &drag_coefficients, double mass)

   B* from the isotropic attitude average of the panel drag areas.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: fn keplerian_step_native(position: [f64; 3], velocity: [f64; 3], mu: f64, dt: f64) -> Result<([f64; 3], [f64; 3]), String>

   Advance inertial position and velocity by ``dt`` seconds under two-body Keplerian motion.

.. describe:: fn sgp4_init(el: &Sgp4Elements) -> Sgp4Record

   Initialise an SGP4/SDP4 record (WGS-72, improved mode).

.. describe:: fn sgp4_teme(rec: &Sgp4Record, tsince: f64) -> (i32, [f64; 3], [f64; 3])

   Evaluate SGP4 at ``tsince`` minutes from epoch in TEME km and km/s, with the reference error code.

.. describe:: fn sgp4_gcrf(rec: &Sgp4Record, jd_utc: f64) -> Result<(i32, [f64; 3], [f64; 3]), String>

   Evaluate SGP4 at a UTC Julian date in GCRF metres and metres per second.

.. describe:: fn parse_tle(line1: &str, line2: &str, verify_checksum: bool) -> Result<TleElements, String>

   Parse two TLE lines.

.. describe:: fn fit_tle(position: [f64; 3], velocity: [f64; 3], julian_date: f64, bstar: f64, fit_iterations: usize, fit_tol_m: f64) -> Result<TleFit, String>

   Fit SGP4 mean elements to a GCRF state at its epoch.

.. describe:: fn average_bstar(areas: &[f64], drag_coefficients: &[f64], mass: f64) -> Result<f64, String>

   B* from the isotropic attitude average of the panel drag areas.
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Keplerian Orbital Propagator <../python_reference/propagation/orbital_propagators/keplerian_orbital_propagator>
Sgp4 Orbital Propagator <../python_reference/propagation/orbital_propagators/sgp4_orbital_propagator>
```

<!-- Python module pages: generated end -->
