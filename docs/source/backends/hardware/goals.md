# Pointing Goals

ADCS pointing goals compute the target body-to-inertial attitude quaternion $\mathbf{q}_{\text{ref}}$ and reference angular velocity $\boldsymbol{\omega}_{\text{ref}}$ at each simulation step:

$$\mathbf{q}_{\text{err}} = \mathbf{q}_{\text{ref}}^{-1} \otimes \mathbf{q}, \qquad \boldsymbol{\omega}_{\text{err}} = \boldsymbol{\omega} - \mathbf{C}(\mathbf{q}_{\text{err}}) \, \boldsymbol{\omega}_{\text{ref}}.$$

## Forward-motion compensation

`CoordinateFMCGoal` slows the boresight footprint so that it moves along the satellite's ground track at $1/n$ of the ground speed, where $n \ge 1$ is `fmc_level`. A slower footprint means less smear for a given exposure time.

Let $t_c$ be the time of closest approach to the target coordinate. At time $t$ body $+Z$ points at the ground point that the target's along-track position had at the slowed time

$$\tau = t_c + \frac{t - t_c}{n}.$$

The sub-satellite point moves from its place at $t_c$ to its place at $\tau$ by a rotation of the Earth-fixed frame; the same rotation carries the target to the aim point, which is kept at the target's height above the WGS84 ellipsoid. The footprint therefore crosses the target at $t_c$ and, if the target is off the ground track, runs parallel to the track through it. The aim point is fixed to the rotating Earth.

- $n = 1$ is nadir pointing when the target is on the ground track. Otherwise it is nadir plus the target's constant cross-track offset.
- Large $n$ approaches `CoordinateGoal` staring at the target.
- Body $+X$ follows the velocity projected normal to the line of sight, as in `CoordinateGoal`.
- Near nadir the pitch rate is larger than the nadir-pointing rate by about $(v_\text{ground}/h)(1 - 1/n)$, for ground speed $v_\text{ground}$ and height $h$. The reference rate is the derivative of the reference attitude.

**Pass window.** The off-nadir angle grows with $|t - t_c|$. The goal follows the pass only while all three hold:

1. the target is above the satellite's horizon;
2. the line of sight is within `max_off_nadir_deg` of nadir (default 45°);
3. the satellite is at least 1° above the horizon as seen from the aim point, so the line of sight never leaves the Earth.

Outside the window the goal returns nadir pointing, with the nadir-pointing rate. The reference steps between the two at the window edges, so the controller sees a slew command there. The test uses only the current position, velocity and time. The goal keeps no memory of the pass.

**Two-body step.** The orbit at $t_c$ and $\tau$ comes from a two-body Kepler step of the current position and velocity, in every backend. On a 500 km orbit with $J_2$, at level 5, the resulting pointing error is about 0.001° at 90 s from closest approach and smaller nearer to it. It grows with the time from closest approach, so a wide window (small $n$ or a large `max_off_nadir_deg`) has a larger error at its edges.

```python
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import CoordinateFMCGoal

# Image Zurich with the footprint slowed to a fifth of the ground speed,
# out to 30 deg off nadir.
goal = CoordinateFMCGoal(lat=47.3769, lon=8.5417, alt=0.4, fmc_level=5, max_off_nadir_deg=30.0)
state_machine = ADCSStateMachine(
    initial="image",
    modes=[ADCSMode("image", goal=goal, controller=controller)],
)
```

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

.. cpp:class:: AlongTrackGoal

   Along-track pointing goal.

.. cpp:class:: CrossTrackGoal

   Cross-track pointing goal.

.. cpp:class:: CoordinateGoal

   Point a body axis toward a WGS84 geodetic target.

.. cpp:class:: CoordinateFMCGoal

   Forward-motion compensation over a WGS84 geodetic target: the boresight
   footprint follows the ground track at ``1 / fmc_level`` of the ground speed
   and crosses the target at closest approach. Constructor:
   ``CoordinateFMCGoal(lat, lon, alt = 0.0, fmc_level = 1.0, max_off_nadir_deg = 45.0)``.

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

.. describe:: struct AlongTrackGoal

   Along-track pointing goal.

.. describe:: struct CrossTrackGoal

   Cross-track pointing goal.

.. describe:: struct CoordinateGoal

   Point a body axis toward a WGS84 geodetic target.

.. describe:: struct CoordinateFMCGoal

   Forward-motion compensation over a WGS84 geodetic target: the boresight
   footprint follows the ground track at ``1 / fmc_level`` of the ground speed
   and crosses the target at closest approach. Constructor:
   ``CoordinateFMCGoal::new(lat, lon, alt, fmc_level, max_off_nadir_deg)``.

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

Orbit Goal <../python_reference/hardware/ADCS_subsystem/goals/_orbit_goal>
Orbital Kernels <../python_reference/hardware/ADCS_subsystem/goals/_orbital_kernels>
Along Track Goal <../python_reference/hardware/ADCS_subsystem/goals/along_track_goal>
Angular Rate Goal <../python_reference/hardware/ADCS_subsystem/goals/angular_rate_goal>
Coordinate Fmc Goal <../python_reference/hardware/ADCS_subsystem/goals/coordinate_fmc_goal>
Coordinate Goal <../python_reference/hardware/ADCS_subsystem/goals/coordinate_goal>
Cross Track Goal <../python_reference/hardware/ADCS_subsystem/goals/cross_track_goal>
Goal <../python_reference/hardware/ADCS_subsystem/goals/goal>
Nadir Goal <../python_reference/hardware/ADCS_subsystem/goals/nadir_goal>
No Goal <../python_reference/hardware/ADCS_subsystem/goals/no_goal>
Quaternion Goal <../python_reference/hardware/ADCS_subsystem/goals/quaternion_goal>
Sun Goal <../python_reference/hardware/ADCS_subsystem/goals/sun_goal>
Two Vector Goal <../python_reference/hardware/ADCS_subsystem/goals/two_vector_goal>
Vector Goal <../python_reference/hardware/ADCS_subsystem/goals/vector_goal>
Velocity Goal <../python_reference/hardware/ADCS_subsystem/goals/velocity_goal>
Zenith Goal <../python_reference/hardware/ADCS_subsystem/goals/zenith_goal>
```

<!-- Python module pages: generated end -->
