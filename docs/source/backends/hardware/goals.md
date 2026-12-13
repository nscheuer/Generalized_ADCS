# Pointing Goals

ADCS pointing goals compute the reference attitude quaternion $\mathbf{q}_{\text{ref}}$ and the reference angular velocity $\boldsymbol{\omega}_{\text{ref}}$ at each control step. The quaternion is scalar-first and takes inertial coordinates to body coordinates, the same convention as the attitude state $\mathbf{q}$. The angular velocity is in the body frame. A goal returns NaN for a part it does not set.

Each controller forms its own error from the reference, and none of them rotates $\boldsymbol{\omega}_{\text{ref}}$:

- `Lovera` and `Wisniewski` use $\mathbf{q}_{\text{err}} = \mathbf{q} \otimes \mathbf{q}_{\text{ref}}^{-1}$ and $\boldsymbol{\omega}_{\text{err}} = \boldsymbol{\omega} - \boldsymbol{\omega}_{\text{ref}}$.
- `QuaternionPD` uses $\mathbf{q}_{\text{err}} = \mathbf{q}_{\text{ref}} \otimes \mathbf{q}^{-1}$ and $\boldsymbol{\omega}_{\text{err}} = \boldsymbol{\omega} - \boldsymbol{\omega}_{\text{ref}}$.
- `MRPFeedbackLinearized` uses the difference of modified Rodrigues parameters, $\boldsymbol{\sigma} - \boldsymbol{\sigma}_{\text{ref}}$.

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
`constrain_roll=True` the `SunGoal` rule fixes roll: body +X lies along the
along-track direction projected normal to the pointing axis, or along the
radial direction when the two are parallel, and the reference rate is the
exact body rate of this frame. In both cases
$\dot{\mathbf{B}}$ comes from a central difference of the field model over
$\pm 1$ s along the two-body arc. A simulation with one of these goals and no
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
   ``boresight`` constructor argument picks the body axis (default +Z).

.. cpp:class:: CoordinateFMCGoal

   Forward-motion-compensated geodetic target pointing goal.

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
   picks the body axis (default +Z).

.. describe:: struct CoordinateFMCGoal

   Forward-motion-compensated geodetic target pointing goal.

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
