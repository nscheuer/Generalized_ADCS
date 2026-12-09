# Pointing Goals

ADCS pointing goals compute the target body-to-inertial attitude quaternion $\mathbf{q}_{\text{ref}}$ and reference angular velocity $\boldsymbol{\omega}_{\text{ref}}$ at each simulation step:

$$\mathbf{q}_{\text{err}} = \mathbf{q}_{\text{ref}}^{-1} \otimes \mathbf{q}, \qquad \boldsymbol{\omega}_{\text{err}} = \boldsymbol{\omega} - \mathbf{C}(\mathbf{q}_{\text{err}}) \, \boldsymbol{\omega}_{\text{ref}}.$$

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
