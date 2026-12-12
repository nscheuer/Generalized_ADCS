# Orbital State

`OrbitalState` represents the translational state of the spacecraft at an epoch Julian date $t_{\mathrm{JD}}$ in Cartesian coordinates:

$$\mathbf{r} \in \mathbb{R}^3 \quad [\mathrm{m}], \qquad \mathbf{v} \in \mathbb{R}^3 \quad [\mathrm{m/s}]$$

Optionally, the orbit may be specified via classical Keplerian elements $(a, e, i, \Omega, \omega, \nu)$, which map to perifocal coordinates via:

$$p = a(1 - e^2), \qquad r = \frac{p}{1 + e\cos\nu}$$

$$\mathbf{r}_{\mathrm{PQW}} = \begin{bmatrix} r\cos\nu \\ r\sin\nu \\ 0 \end{bmatrix}, \qquad \mathbf{v}_{\mathrm{PQW}} = \sqrt{\frac{\mu}{p}} \begin{bmatrix} -\sin\nu \\ e + \cos\nu \\ 0 \end{bmatrix}$$

## Two-line element sets

`OrbitalState.from_tle(line1, line2, julian_date=None)` evaluates a TLE with
SGP4 at its epoch (or at the UTC `julian_date`) and returns the GCRF state in
metres and metres per second (see
[Orbital Propagators](../propagation/orbital_propagators.md)).
`to_tle(satellite_number=99999, classification="U")` formats the osculating
elements of the state as TLE lines with B\* = 0. A TLE holds SGP4 mean
elements, so these lines are an approximation, not an SGP4 fit; `fit_tle` in
the propagation package fits one.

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

   .. cpp:function:: Vector3 body_position(const std::string &cache_key, int body_id)

      Return the Earth-centered position (in meters) of a celestial body at the state epoch. The UTC epoch is converted to TDB for the ephemeris query; the cache is cleared when the epoch or ephemeris changes.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: const EARTH_MU: f64

   Standard Earth gravitational parameter $\mu$ in $\mathrm{m}^3/\mathrm{s}^2$.

.. describe:: const KM_TO_M: f64

   Conversion factor from kilometers to meters.

.. describe:: enum BodyPositionError<E>

   Error from ``OrbitalState::body_position``: ``Epoch(&'static str)`` when the UTC epoch cannot be converted to TDB, ``Ephemeris(E)`` when the ephemeris query fails.

.. describe:: fn keplerian_to_cartesian(elements: KeplerianElements, mu: f64) -> Result<(Vector3, Vector3), &'static str>

   Convert classical Keplerian elements ``[a, e, i, raan, argp, nu]`` to Cartesian ``(position, velocity)``.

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

.. describe:: fn OrbitalState::cartesian(&self) -> Result<(Vector3, Vector3), &'static str>

   Return the Cartesian ``(position, velocity)`` vectors, converting from Keplerian elements if needed.

.. describe:: fn OrbitalState::body_position<E>(&self, body_id: i32, ephemeris: impl FnOnce(i32, f64) -> Result<Vector3, E>) -> Result<Vector3, BodyPositionError<E>>

   Return the Earth-centered position (in meters) of a celestial body at the state epoch. ``ephemeris(body_id, julian_date)`` takes a TDB Julian date and returns km; the UTC epoch is converted to TDB for the query.
```
:::

::::
