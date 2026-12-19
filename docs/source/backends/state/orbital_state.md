# Orbital State

`OrbitalState` represents the translational state of the spacecraft at an epoch Julian date $t_{\mathrm{JD}}$ (UTC) in Cartesian coordinates:

$$\mathbf{r} \in \mathbb{R}^3 \quad [\mathrm{m}], \qquad \mathbf{v} \in \mathbb{R}^3 \quad [\mathrm{m/s}]$$

Optionally, the orbit may be specified via classical Keplerian elements $(a, e, i, \Omega, \omega, \nu)$, which map to perifocal coordinates via:

$$p = a(1 - e^2), \qquad r = \frac{p}{1 + e\cos\nu}$$

$$\mathbf{r}_{\mathrm{PQW}} = \begin{bmatrix} r\cos\nu \\ r\sin\nu \\ 0 \end{bmatrix}, \qquad \mathbf{v}_{\mathrm{PQW}} = \sqrt{\frac{\mu}{p}} \begin{bmatrix} -\sin\nu \\ e + \cos\nu \\ 0 \end{bmatrix}$$

and are rotated to the inertial frame by $R_3(-\Omega) R_1(-i) R_3(-\omega)$
(Vallado 2013, Algorithm 10, COE2RV). A state built with `from_keplerian`
converts lazily when `position` or `velocity` is read, using the TT-compatible Earth GM from EGM2008
$\mu = 3.986004415 \times 10^{14}\ \mathrm{m^3/s^2}$. SGP4 retains WGS-72 internally.
Elements are in metres and
radians. The forward map also accepts hyperbolic elements ($a < 0$, $e > 1$)
as long as $p > 0$ and $1 + e\cos\nu > 0$.

## Cartesian to Keplerian elements

`to_keplerian(mu=3.986004415e14)` returns
`(semi_major_axis, eccentricity, inclination, ascending_node, argument_of_periapsis, true_anomaly)`,
the same order and units as `from_keplerian`, so the pair round-trips. It
follows Vallado's RV2COE (Algorithm 9):

$$\mathbf{h} = \mathbf{r} \times \mathbf{v}, \qquad \mathbf{n} = \hat{\mathbf{z}} \times \mathbf{h}, \qquad \mathbf{e} = \frac{\mathbf{v} \times \mathbf{h}}{\mu} - \frac{\mathbf{r}}{r}$$

$$a = -\frac{\mu}{2\mathcal{E}}, \quad \mathcal{E} = \frac{v^2}{2} - \frac{\mu}{r}, \qquad i = \operatorname{atan2}(|\mathbf{n}|, h_z)$$

$\Omega$, $\omega$ and $\nu$ are the angles from $\hat{\mathbf{x}}$ to $\mathbf{n}$,
from $\mathbf{n}$ to $\mathbf{e}$ and from $\mathbf{e}$ to $\mathbf{r}$, measured
about $\mathbf{h}$ with `atan2`. All angles are wrapped to $[0, 2\pi)$. Only a result that rounds to
$2\pi$ becomes zero. Keeping representable angles just below $2\pi$
preserves the position when converting back to Cartesian coordinates.

Circular ($e \le 10^{-12}$) and equatorial ($|\mathbf{n}| \le 10^{-12} |\mathbf{h}|$)
orbits leave some angles undefined. They are set to zero, and the remaining
angle is chosen so that `from_keplerian` reproduces the state (the GenADCS 0.2.2
convention):

| Orbit | $\Omega$ | $\omega$ | $\nu$ |
| --- | --- | --- | --- |
| Circular, inclined | from $\hat{\mathbf{x}}$ to $\mathbf{n}$ | 0 | argument of latitude $u$ (from $\mathbf{n}$ to $\mathbf{r}$) |
| Elliptic, equatorial | 0 | longitude of periapsis (from $\hat{\mathbf{x}}$ to $\mathbf{e}$) | from $\mathbf{e}$ to $\mathbf{r}$ |
| Circular, equatorial | 0 | 0 | true longitude $\lambda$ (from $\hat{\mathbf{x}}$ to $\mathbf{r}$) |

Equatorial angles from $\hat{\mathbf{x}}$ are measured in the direction of
motion, so they run clockwise about $+\hat{\mathbf{z}}$ for a retrograde orbit
($i = \pi$). Vallado returns the special angles ($u$, $\lambda$, the true
longitude of periapsis) separately; GenADCS folds them into $\omega$ and $\nu$.

Radial states ($\mathbf{h} = 0$), a zero position and unbound orbits
($\mathcal{E} \ge 0$) raise `ValueError`. At escape speed the two energy
terms can cancel to either sign. The conversion treats energies within
$8\,\epsilon\,\mu/r$ of zero as parabolic, where $\epsilon = 2^{-52}$ is
the spacing of double-precision numbers at 1.

Reference: D. A. Vallado, *Fundamentals of Astrodynamics and Applications*,
4th ed., Microcosm Press, 2013, Algorithms 9 and 10.

## Two-line element sets

`OrbitalState.from_tle(line1, line2, julian_date=None)` evaluates a TLE with
SGP4 at its epoch (or at the UTC `julian_date`) and returns the GCRF state in
metres and metres per second (see
[Orbital Propagators](../propagation/orbital_propagators.md)).

`to_tle(satellite_number=99999, classification="U")` rotates the GCRF
position and velocity into TEME at the state epoch. The frame rotation uses
Terrestrial Time (TT), while the printed epoch stays in UTC. Export supports
UTC dates from 1 January 1972 (start of the leap-second table) through 2056
(the last year representable in the two-digit TLE epoch).

The output uses osculating elements with B\* = 0. Propagating these lines
with SGP4 can miss the input position by kilometres even at the epoch.
Use `fit_tle` in the propagation package to fit SGP4 mean elements.

## Celestial body positions

`body_position`, `sun_position`, `earth_position` and `moon_position` return the Earth-centered (geometric) position of the body in meters at the state epoch. The epoch $t_{\mathrm{JD}}$ is a UTC Julian date; it is converted to TDB before the ephemeris is queried, and the ephemeris result (km) is converted to meters. An ephemeris passed to `OrbitalState` therefore takes a TDB Julian date and returns km, as `DE421.position` does. Results are cached until the epoch or the ephemeris changes.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.state.orbital_state
   :members:
   :undoc-members: false
   :show-inheritance:
```
:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni

.. cpp:var:: inline constexpr double kEarthMu = 3.986004415e14

   TT-compatible Earth gravitational parameter in m^3/s^2.

.. cpp:function:: std::pair<Vector3, Vector3> keplerian_to_cartesian(const KeplerianElements &elements, double mu)

   Convert classical Keplerian elements ``[a, e, i, raan, argp, nu]`` (m, rad) to Cartesian ``(position, velocity)`` (COE2RV). Throws ``std::invalid_argument`` for elements that do not describe a conic.

.. cpp:function:: KeplerianElements cartesian_to_keplerian(const Vector3 &position, const Vector3 &velocity, double mu)

   Convert a Cartesian state to classical elliptic elements (RV2COE) with the convention above. Throws ``std::invalid_argument`` for a zero position, a radial state or an unbound orbit.

.. cpp:class:: EphemerisProvider

   Abstract interface for querying celestial body positions at a Julian date.

   .. cpp:function:: virtual Vector3 position(int body_id, double julian_date) const = 0

      Return the Earth-centered position vector (in km) of a celestial body at a given TDB Julian date.

.. cpp:struct:: OrbitalState

   Spacecraft orbital state with Cartesian vectors, epoch, and optional ephemeris.

   .. cpp:member:: std::optional<Vector3> position

      Optional Cartesian position vector in meters.

   .. cpp:member:: std::optional<Vector3> velocity

      Optional Cartesian velocity vector in m/s.

   .. cpp:member:: double julian_date

      Epoch Julian date (UTC).

   .. cpp:member:: std::shared_ptr<const EphemerisProvider> ephemeris

      Optional ephemeris provider for celestial body queries.

   .. cpp:member:: std::map<std::string, Vector3> body_positions

      Cached celestial body positions in meters keyed by body name.

   .. cpp:member:: double body_positions_julian_date

      Epoch Julian date the cached body positions were computed for.

   .. cpp:member:: std::shared_ptr<const EphemerisProvider> body_positions_ephemeris

      Ephemeris provider the cached body positions were computed with.

   .. cpp:member:: std::optional<KeplerianElements> keplerian_elements

      Optional classical Keplerian orbital elements.

   .. cpp:function:: OrbitalState(const std::optional<Vector3> &position_value, const std::optional<Vector3> &velocity_value, double julian_date_value, const std::optional<KeplerianElements> &elements = std::nullopt, std::shared_ptr<const EphemerisProvider> ephemeris_value = nullptr)

      Construct an OrbitalState from optional Cartesian vectors, epoch, Keplerian elements, and ephemeris.

   .. cpp:function:: Vector3 cartesian_position() const

      Return the Cartesian position vector in meters.

   .. cpp:function:: Vector3 cartesian_velocity() const

      Return the Cartesian velocity vector in m/s.

   .. cpp:function:: std::pair<Vector3, Vector3> cartesian() const

      Return the Cartesian ``(position, velocity)``, converting Keplerian elements with ``kEarthMu`` when the state has no vectors.

   .. cpp:function:: KeplerianElements to_keplerian(double mu = kEarthMu) const

      Return the classical elements ``[a, e, i, raan, argp, nu]`` of the state.

   .. cpp:function:: Vector3 body_position(const std::string &cache_key, int body_id)

      Return the Earth-centered position (in meters) of a celestial body at the state epoch. The UTC epoch is converted to TDB for the ephemeris query; the cache is cleared when the epoch or ephemeris changes.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: const EARTH_MU: f64

   TT-compatible Earth gravitational parameter $\mu$ in $\mathrm{m}^3/\mathrm{s}^2$.

.. describe:: const KM_TO_M: f64

   Conversion factor from kilometers to meters.

.. describe:: enum BodyPositionError<E>

   Error from ``OrbitalState::body_position``: ``Epoch(&'static str)`` when the UTC epoch cannot be converted to TDB, ``Ephemeris(E)`` when the ephemeris query fails.

.. describe:: fn keplerian_to_cartesian(elements: KeplerianElements, mu: f64) -> Result<(Vector3, Vector3), &'static str>

   Convert classical Keplerian elements ``[a, e, i, raan, argp, nu]`` to Cartesian ``(position, velocity)``.

.. describe:: fn cartesian_to_keplerian(position: Vector3, velocity: Vector3, mu: f64) -> Result<KeplerianElements, &'static str>

   Convert a Cartesian state to classical elliptic elements ``[a, e, i, raan, argp, nu]`` (RV2COE) with the convention above.

.. describe:: struct OrbitalState

   Spacecraft orbital state with Cartesian vectors, epoch, and optional Keplerian elements.

   :field position: ``Option<Vector3>`` — Optional Cartesian position vector in meters.
   :field velocity: ``Option<Vector3>`` — Optional Cartesian velocity vector in m/s.
   :field julian_date: ``f64`` — Epoch Julian date (UTC).
   :field keplerian_elements: ``Option<KeplerianElements>`` — Optional classical Keplerian elements ``[a, e, i, raan, argp, nu]``.

.. describe:: fn OrbitalState::new_cartesian(position: Option<Vector3>, velocity: Option<Vector3>, julian_date: f64) -> Result<Self, &'static str>

   Construct an ``OrbitalState`` from optional Cartesian position and velocity vectors.

.. describe:: fn OrbitalState::new_keplerian(elements: KeplerianElements, julian_date: f64) -> Result<Self, &'static str>

   Construct an ``OrbitalState`` from classical Keplerian elements ``[a, e, i, raan, argp, nu]``.

.. describe:: fn OrbitalState::keplerian(&self, mu: f64) -> Result<KeplerianElements, &'static str>

   Return the classical elements of the state, converting stored elements to Cartesian first.

.. describe:: fn OrbitalState::cartesian(&self) -> Result<(Vector3, Vector3), &'static str>

   Return the Cartesian ``(position, velocity)`` vectors, converting from Keplerian elements if needed.

.. describe:: fn OrbitalState::body_position<E>(&self, body_id: i32, ephemeris: impl FnOnce(i32, f64) -> Result<Vector3, E>) -> Result<Vector3, BodyPositionError<E>>

   Return the Earth-centered position (in meters) of a celestial body at the state epoch. ``ephemeris(body_id, julian_date)`` takes a TDB Julian date and returns km; the UTC epoch is converted to TDB for the query.
```
:::

::::
