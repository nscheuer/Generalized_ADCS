# Pointing Goals

ADCS pointing goals compute the reference attitude quaternion $\mathbf{q}_{\text{ref}}$ and the reference angular velocity $\boldsymbol{\omega}_{\text{ref}}$ at each control step. The quaternion is scalar-first and takes inertial coordinates to body coordinates, the same convention as the attitude state $\mathbf{q}$. The angular velocity is in the body frame. A goal returns NaN for a part it does not set.

At setup, all three backends read the same goal fields into immutable
records. Use an exported goal class when configuring a simulation. A subclass
that overrides `reference()` raises `NotImplementedError` during setup because
the compiled loop cannot execute that override. See
[Adding a goal](../../contributing/adding_a_goal.md) to implement a new law.

Each controller forms its own error from the reference, and none of them rotates $\boldsymbol{\omega}_{\text{ref}}$:

- `Lovera`, `Wisniewski` and `WisniewskiPD` use $\mathbf{q}_{\text{err}} = \mathbf{q} \otimes \mathbf{q}_{\text{ref}}^{-1}$ and $\boldsymbol{\omega}_{\text{err}} = \boldsymbol{\omega} - \boldsymbol{\omega}_{\text{ref}}$.
- `QuaternionPD` uses $\mathbf{q}_{\text{err}} = \mathbf{q}_{\text{ref}} \otimes \mathbf{q}^{-1}$ and $\boldsymbol{\omega}_{\text{err}} = \boldsymbol{\omega} - \boldsymbol{\omega}_{\text{ref}}$.
- `MRPFeedbackLinearized` uses the difference of modified Rodrigues parameters, $\boldsymbol{\sigma} - \boldsymbol{\sigma}_{\text{ref}}$.

## Mounting a boresight with fixed roll

With `constrain_roll=True`, the orbit, Sun, magnetic-field and coordinate goals
first build the reference frame for body +Z. A custom `boresight` rotates that
frame and its reference rate through the shortest rotation from +Z to the
specified body axis. Very small mounting tilts still count.

At −Z, many half-turns align the boresight. GenADCS uses a half-turn about
body +X. This convention also applies when the normalized axis points
toward −Z and its horizontal length is at most four double-precision machine
epsilons (about $8.88 \times 10^{-16}$). That keeps `[sin(pi), 0, cos(pi)]`
and `[0, 0, -1]` at the same roll.

Above this roundoff threshold, the rotation axis depends on the azimuth of
the mounting tilt. Approaching −Z along different meridians can therefore
give different rolls even when the boresights nearly coincide.

## Sun pointing and roll

`SunGoal()` aligns the boresight with the Sun by the shortest rotation and leaves roll free. Use this default when only the pointing direction matters.

With `constrain_roll=True`, the goal projects the along-track unit vector onto the plane perpendicular to the Sun line to set roll. At low solar beta angles the two directions can become nearly parallel or antiparallel. The projected vector then becomes small, so normalizing it can produce a rapid roll or a flip even while the Sun direction barely moves. Below a projected length of $10^{-10}$ the goal uses the radial direction instead. This fallback handles exact alignment but does not ensure a continuous roll reference. Check `goal_rate` and the available wheel torque through these crossings if your mission requires fixed roll.

## Magnetic-field goals

`BFieldGoal`, `AntiBFieldGoal` and `PerpBFieldGoal` point body +Z (or the
`boresight` argument) along a direction built from the local field
$\mathbf{B}$ of `environment.magnetic_field` (IGRF14, CHAOS8 or WMM) at the
spacecraft:

| Goal | Pointing direction |
| --- | --- |
| `BFieldGoal` | $\hat{\mathbf{B}}$ |
| `AntiBFieldGoal` | $-\hat{\mathbf{B}}$ |
| `PerpBFieldGoal` | $\hat{\mathbf{B}}\times\hat{\mathbf{v}}$ normalized; $\hat{\mathbf{B}}\times\mathbf{e}_x$, then $\hat{\mathbf{B}}\times\mathbf{e}_y$, when its norm is below $10^{-6}$ |

Roll follows the `constrain_roll` flag of the orbit goals. With
`constrain_roll=False` (the default) the reference is the shortest-arc rotation
from the current attitude that puts the boresight on the pointing direction
$\hat{\mathbf{z}}$, and the reference rate is
$\hat{\mathbf{z}}\times\dot{\hat{\mathbf{z}}}$ in body axes. With
`constrain_roll=True` the default constrained `SunGoal` rule fixes roll: body +X lies along the
along-track direction projected normal to the pointing axis, or along the
radial direction when the two are parallel, and the reference rate is the
exact body rate of this frame. In both cases
$\dot{\mathbf{B}}$ is the exact rate of the field model along the motion:
the field gradient times the velocity, plus the Earth's rotation under the
spacecraft and the secular variation of the coefficients (static CHAOS field
excepted). A simulation with one of these goals and no
field model stops at setup with a `ValueError`. A standalone
`goal.reference(state, epoch_jd, runtime)` reads the model from
`runtime.magnetic_kind` (1 IGRF14, 2 CHAOS8, 3 WMM).

Differences from 0.2.2 (`BField_Goal`, `AntiBField_Goal`, `PerpBField_Goal`):
those had free roll, as the default here does, and a zero reference rate (the
perpendicular goal used the inertial orbital rate $\mathbf{r}\times\mathbf{v}/\|\mathbf{r}\|^2$);
here the rate is the turn rate of the pointing direction, because a zero rate
makes the controller lag a target that turns at about twice the orbital rate.
`constrain_roll=True` is new. The boresight is a body vector rather than a
named boresight.

## Choosing a Sun roll reference

`SunGoal()` points the boresight toward the Sun by the shortest rotation
and leaves roll free. To fix roll, choose a secondary direction that stays
well separated from the Sun line over the planned orbit.

- `SunGoal(constrain_roll=True)` projects the along-track direction
  (`roll_reference="along_track"`). At low solar beta angles the Sun lies
  near the orbital plane and can pass close to this direction or its opposite.
- `SunGoal(constrain_roll=True, roll_reference="orbit_normal")` projects
  the unit vector along $\mathbf r\times\mathbf v$. It stays well defined
  at low beta, including when the Sun crosses the along-track direction.
  It can become singular near $|\beta| = 90^\circ$ when the Sun lies along
  the orbit normal or its opposite. This option requires constrained roll.

For the default boresight, body +Z points toward the Sun and +X follows
the projected unit direction. The reference rate includes the derivative
of that projection under two-body motion. Either choice can demand rapid
roll near alignment. Below a projected length of $10^{-10}$ the goal falls
back to the radial direction. This keeps the frame defined at alignment
but does not guarantee a continuous roll. Check `goal_rate` through the
crossings before selecting a reference.

## Forward-motion compensation

At level $n$ (`fmc_level`, at least 1), `CoordinateFMCGoal` advances an imaging footprint along the ground track using a clock slowed by a factor of $n$. This reduces image smear during exposure.

The sub-satellite point $P(t)$ is where geocentric nadir intersects WGS84. In Earth-fixed coordinates, let $T$ be the target at zero altitude. The centre of this pass minimizes the straight-line distance between those two surface points.

$$t_c = \arg\min_t \|P(t)-T\|^2, \qquad \tau = t_c + \frac{t-t_c}{n}.$$

A climbing spacecraft can reach minimum slant range before it passes overhead. Using the two surface points keeps the footprint on target at ground-track crossing even when the orbit is eccentric.

Apply the shortest rotation from the direction of $P(t_c)$ to that of $P(\tau)$ to the target direction. Intersect the resulting direction with WGS84 and add the target height along the local ellipsoid normal. Body $+Z$ points at this aim point.

- For an on-track surface target, $n=1$ gives nadir pointing. At higher levels the footprint speed is the ground speed at $\tau$ divided by $n$.
- For an off-track target, the rotation carries its offset along the track. The speed reduction is approximate.
- Large $n$ approaches `CoordinateGoal` staring at the target.
- Body $+X$ follows the velocity projected normal to the line of sight, so the footprint moves along body $+X$. `constrain_roll=False` leaves roll free instead. See "Coordinate goals and roll" below.
- Near nadir the pitch rate is larger than the nadir-pointing rate by about $(v_\text{ground}/h)(1 - 1/n)$, for ground speed $v_\text{ground}$ and height $h$. The reference rate is the derivative of the reference attitude.

**Pass window.** The goal tracks the footprint while all three conditions hold.

1. The spacecraft is above the target's local WGS84 horizon.
2. The angle from nadir to the aim point is at most `max_off_nadir_deg` (default 45°).
3. The spacecraft is at least 1° above the aim point's local WGS84 horizon. This margin applies at the requested altitude.

Outside the window the goal returns nadir pointing with the nadir rate. The reference steps at the boundaries. Allow time for the controller to settle before exposing an image. The goal keeps no memory of earlier passes.

**Circular equatorial passes.** Ground longitude drifts at a constant rate.
At level $n$, the footprint longitude relative to the target is the
spacecraft's signed longitude difference divided by $n$. The calculation
uses this angle directly to avoid losing precision near synchronous motion.
An exactly stationary ground track has no unique closest pass, so the goal
uses nadir pointing.

**Two-body step.** The orbit at $t_c$ and $\tau$ comes from a two-body Kepler step of the current position and velocity, in every backend. On a 500 km orbit with $J_2$, at level 5, the resulting pointing error is about 0.001° at 90 s from closest approach and smaller nearer to it. It grows with the time from closest approach, so a wide window (small $n$ or a large `max_off_nadir_deg`) has a larger error at its edges.

```python
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import CoordinateFMCGoal

# Image Zurich with the footprint slowed to a fifth of the ground speed,
# out to 30 deg off nadir.
goal = CoordinateFMCGoal(lat=47.3769, lon=8.5417, alt_km=0.4, fmc_level=5, max_off_nadir_deg=30.0)
state_machine = ADCSStateMachine(
    initial="image",
    modes=[ADCSMode("image", goal=goal, controller=controller)],
)
```

## Coordinate goals and roll

`CoordinateGoal` and `CoordinateFMCGoal` take the `constrain_roll` flag of the other pointing goals as their last argument.

| `constrain_roll` | Attitude | Reference rate |
| --- | --- | --- |
| `False` (default of `CoordinateGoal`) | the shortest-arc rotation from the current attitude that puts the boresight on the line of sight $\hat{\mathbf{z}}$ | $\hat{\mathbf{z}}\times\dot{\hat{\mathbf{z}}}$ in body axes, with no component along the boresight |
| `True` (default of `CoordinateFMCGoal`) | boresight on the line of sight and body $+X$ along the inertial velocity projected normal to it | the rate of this frame, including its roll |

A custom `CoordinateGoal` boresight rotates the fixed-roll frame by the minimal rotation that takes $+Z$ to it.

$\dot{\hat{\mathbf{z}}}$ is exact: it includes the spacecraft velocity and the full rate of the Earth-orientation matrix (rotation, precession and nutation). For `CoordinateFMCGoal` it also includes the motion of the slowed aim point (closest approach stays fixed along the two-body orbit); its forward-motion model turns the Earth at the nominal 7.292115e-5 rad/s, as before. Outside its pass window `CoordinateFMCGoal` uses the nadir direction for $\hat{\mathbf{z}}$ in both cases.

Fixed roll is undefined when both the velocity and the radial direction are parallel to the line of sight, and the goal then raises `ValueError`. Free roll does not have this limit. `CoordinateFMCGoal` fixes roll by default because an imager needs the footprint to move along a known detector axis.

An `InFOV` trigger without a `goal` points at its ground point with the default `CoordinateGoal`, so roll is free. Pass `goal=CoordinateGoal(lat, lon, alt, constrain_roll=True)` to fix it.

A saved configuration written before this option existed loads its coordinate goals with `constrain_roll=True`.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.goal
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.quaternion_goal
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.angular_rate_goal
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.nadir_goal
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.zenith_goal
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.sun_goal
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.velocity_goal
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.bfield_goal
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.anti_bfield_goal
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.perp_bfield_goal
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.along_track_goal
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.cross_track_goal
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.coordinate_goal
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.coordinate_fmc_goal
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.vector_goal
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.two_vector_goal
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.goals.no_goal
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::goals

.. cpp:class:: Goal

   Base class for attitude and angular-rate pointing goals.

.. cpp:class:: QuaternionGoal

   Fixed or time-varying target attitude quaternion goal.

.. cpp:class:: AngularRateGoal

   Target body angular-rate goal.

.. cpp:class:: NadirGoal

   Point a body axis toward the Earth nadir direction.

.. cpp:class:: ZenithGoal

   Point a body axis toward the Earth zenith direction.

.. cpp:class:: SunGoal

   Point a body axis toward the Sun.

.. cpp:class:: VelocityGoal

   Point a body axis along the orbital velocity vector.

.. cpp:class:: BFieldGoal

   Point a body axis along the local magnetic field.

.. cpp:class:: AntiBFieldGoal

   Point a body axis against the local magnetic field.

.. cpp:class:: PerpBFieldGoal

   Point a body axis perpendicular to the local magnetic field and the velocity.

.. cpp:class:: AlongTrackGoal

   Along-track pointing goal.

.. cpp:class:: CrossTrackGoal

   Cross-track pointing goal.

.. cpp:class:: CoordinateGoal

   Point a body axis toward a WGS84 geodetic target. The optional
   ``boresight`` constructor argument picks the body axis (default +Z), and
   ``constrain_roll`` fixes roll (default ``false``).

.. cpp:class:: CoordinateFMCGoal

   Forward-motion compensation over a WGS84 geodetic target: the boresight
   footprint follows the ground track at ``1 / fmc_level`` of the ground speed
   and crosses the target at closest ground-track approach.
   ``CoordinateFMCGoal(lat, lon, alt_km = 0.0, fmc_level = 1.0, max_off_nadir_deg = 45.0, constrain_roll = true)``.

.. cpp:class:: VectorGoal

   Align a body axis with an inertial reference vector.

.. cpp:class:: TwoVectorGoal

   Two-vector TRIAD-style attitude goal.

.. cpp:class:: NoGoal

   Null pointing goal.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: trait Goal

   Base trait for attitude and angular-rate pointing goals.

.. describe:: struct QuaternionGoal

   Target attitude quaternion goal.

.. describe:: struct AngularRateGoal

   Target body angular-rate goal.

.. describe:: struct NadirGoal

   Point a body axis toward the Earth nadir direction.

.. describe:: struct ZenithGoal

   Point a body axis toward the Earth zenith direction.

.. describe:: struct SunGoal

   Point a body axis toward the Sun.

.. describe:: struct VelocityGoal

   Point a body axis along the orbital velocity vector.

.. describe:: struct BFieldGoal

   Point a body axis along the local magnetic field.

.. describe:: struct AntiBFieldGoal

   Point a body axis against the local magnetic field.

.. describe:: struct PerpBFieldGoal

   Point a body axis perpendicular to the local magnetic field and the velocity.

.. describe:: struct AlongTrackGoal

   Along-track pointing goal.

.. describe:: struct CrossTrackGoal

   Cross-track pointing goal.

.. describe:: struct CoordinateGoal

   Point a body axis toward a WGS84 geodetic target. ``with_boresight(Some(b))``
   picks the body axis (default +Z), and ``with_constrain_roll(true)`` fixes
   roll (free by default).

.. describe:: struct CoordinateFMCGoal

   Forward-motion compensation over a WGS84 geodetic target: the boresight
   footprint follows the ground track at ``1 / fmc_level`` of the ground speed
   and crosses the target at closest ground-track approach.
   ``CoordinateFMCGoal::new(lat, lon, alt_km, fmc_level, max_off_nadir_deg)``.
   ``with_constrain_roll(false)`` leaves roll free (fixed by default).

.. describe:: struct VectorGoal

   Align a body axis with an inertial reference vector.

.. describe:: struct TwoVectorGoal

   Two-vector TRIAD-style attitude goal.

.. describe:: struct NoGoal

   Null pointing goal.
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Bfield Kernels <../python_reference/hardware/ADCS_subsystem/goals/_bfield_kernels>
Magnetic Field Goal <../python_reference/hardware/ADCS_subsystem/goals/_magnetic_field_goal>
Orbit Goal <../python_reference/hardware/ADCS_subsystem/goals/_orbit_goal>
Orbital Kernels <../python_reference/hardware/ADCS_subsystem/goals/_orbital_kernels>
Along Track Goal <../python_reference/hardware/ADCS_subsystem/goals/along_track_goal>
Angular Rate Goal <../python_reference/hardware/ADCS_subsystem/goals/angular_rate_goal>
Anti Bfield Goal <../python_reference/hardware/ADCS_subsystem/goals/anti_bfield_goal>
Bfield Goal <../python_reference/hardware/ADCS_subsystem/goals/bfield_goal>
Coordinate Fmc Goal <../python_reference/hardware/ADCS_subsystem/goals/coordinate_fmc_goal>
Coordinate Goal <../python_reference/hardware/ADCS_subsystem/goals/coordinate_goal>
Cross Track Goal <../python_reference/hardware/ADCS_subsystem/goals/cross_track_goal>
Goal <../python_reference/hardware/ADCS_subsystem/goals/goal>
Nadir Goal <../python_reference/hardware/ADCS_subsystem/goals/nadir_goal>
No Goal <../python_reference/hardware/ADCS_subsystem/goals/no_goal>
Perp Bfield Goal <../python_reference/hardware/ADCS_subsystem/goals/perp_bfield_goal>
Quaternion Goal <../python_reference/hardware/ADCS_subsystem/goals/quaternion_goal>
Sun Goal <../python_reference/hardware/ADCS_subsystem/goals/sun_goal>
Two Vector Goal <../python_reference/hardware/ADCS_subsystem/goals/two_vector_goal>
Vector Goal <../python_reference/hardware/ADCS_subsystem/goals/vector_goal>
Velocity Goal <../python_reference/hardware/ADCS_subsystem/goals/velocity_goal>
Zenith Goal <../python_reference/hardware/ADCS_subsystem/goals/zenith_goal>
```

<!-- Python module pages: generated end -->
