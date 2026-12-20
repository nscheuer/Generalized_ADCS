# Reference Frames (`helpers.math.frames`)

Direction cosine matrices, vector/covariance transformations, and celestial/terrestrial/orbital frame conversions (`GCRF`, `ECEF`, `TEME`, `LVLH`, `Body`, and WGS-84 geodetic).

## LVLH axes

`gcrf_to_lvlh_matrix(position, velocity)` returns the rotation from GCRF to the local-vertical local-horizontal frame whose axes are $\hat{\mathbf{x}} = \mathbf{r}/\|\mathbf{r}\|$ (radial, outward), $\hat{\mathbf{z}} = (\mathbf{r}\times\mathbf{v})/\|\mathbf{r}\times\mathbf{v}\|$ (orbit normal) and $\hat{\mathbf{y}} = \hat{\mathbf{z}}\times\hat{\mathbf{x}}$ (along-track, in the orbital plane). This is the radial, along-track, cross-track triad. Other sources use the name LVLH for a frame with $z$ toward the Earth; check which one an external tool means before you compare angles.

## Mathematical Model

Given a direction cosine matrix $R_{B\leftarrow A} \in SO(3)$ mapping vectors from frame $A$ to frame $B$, vectors and $3\times 3$ covariance matrices transform as:

$$
\mathbf{v}_B = R_{B\leftarrow A}\,\mathbf{v}_A, \qquad P_B = R_{B\leftarrow A}\,P_A\,R_{B\leftarrow A}^T.
$$

The GCRF-to-ECEF transformation follows the IAU-76/FK5 reduction:

$$
R_{\text{ECEF}\leftarrow\text{GCRF}} = W(x_p, y_p)\,R_z(\text{GAST})\,N(\text{JD}_{\text{TT}})\,P(\text{JD}_{\text{TT}}).
$$

## Comparing LVLH vectors with the viewer

For a vector transformed by `gcrf_to_lvlh_matrix`, label the components
radial outward (R), transverse along track (S) and orbit normal (W).
The [viewer](../../../learning_genadcs/viewer.md) uses a nadir-pointing LVLH
frame, so those same components appear as `(S, -W, -R)`. On an eccentric
orbit the along-track axis follows the transverse part of velocity alone.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.helpers.math.frames.frames
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.helpers.math.frames.conversions
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::frames

.. cpp:function:: Matrix3 inertial_to_body_matrix(const Quaternion &quaternion_body_from_inertial)

   Compute the 3x3 direction cosine matrix from inertial to body frame.

.. cpp:function:: Matrix3 body_to_inertial_matrix(const Quaternion &quaternion_body_from_inertial)

   Compute the 3x3 direction cosine matrix from body to inertial frame.

.. cpp:function:: Vector3 inertial_to_body(const Vector3 &vector_inertial, const Quaternion &quaternion_body_from_inertial)

   Rotate a 3D vector from inertial to body frame.

.. cpp:function:: Vector3 body_to_inertial(const Vector3 &vector_body, const Quaternion &quaternion_body_from_inertial)

   Rotate a 3D vector from body to inertial frame.

.. cpp:function:: Vector3 transform_vector(const Vector3 &vector, const Matrix3 &source_to_target)

   Transform a 3D vector using a 3x3 rotation matrix.

.. cpp:function:: Matrix3 transform_covariance(const Matrix3 &covariance_source, const Matrix3 &source_to_target)

   Transform a 3x3 covariance matrix: R * P * R^T.

.. cpp:class:: FrameContext

   Context parameters required for frame transformations.

.. cpp:function:: Matrix3 gcrf_to_lvlh_matrix(const Vector3 &position_gcrf, const Vector3 &velocity_gcrf)

   Compute the 3x3 rotation matrix from GCRF to LVLH frame.

.. cpp:function:: Matrix3 gcrf_to_ecef_matrix(double jd_ut1, double jd_tt, double xp = 0.0, double yp = 0.0)

   Compute the 3x3 rotation matrix from GCRF to ECEF (ITRF) frame.

.. cpp:function:: Matrix3 ecef_to_gcrf_matrix(double jd_ut1, double jd_tt, double xp = 0.0, double yp = 0.0)

   Compute the 3x3 rotation matrix from ECEF (ITRF) to GCRF frame.

.. cpp:function:: Matrix3 gcrf_to_teme_matrix(double jd_tt)

   Compute the 3x3 rotation matrix from GCRF to TEME frame.

.. cpp:function:: Matrix3 teme_to_gcrf_matrix(double jd_tt)

   Compute the 3x3 rotation matrix from TEME to GCRF frame.

.. cpp:function:: Matrix3 teme_to_ecef_matrix(double jd_ut1, double xp = 0.0, double yp = 0.0)

   Compute the 3x3 rotation matrix from TEME to ECEF frame.

.. cpp:function:: Matrix3 ecef_to_teme_matrix(double jd_ut1, double xp = 0.0, double yp = 0.0)

   Compute the 3x3 rotation matrix from ECEF to TEME frame.

.. cpp:function:: Matrix3 frame_rotation(Frame source, Frame target, const FrameContext &context = {})

   Compute the 3x3 rotation matrix from source frame to target frame. The
   ``FrameContext`` must carry the epochs the pair needs: GCRF to TEME (and
   back) requires ``jd_tt`` only; every pair involving ECEF requires both
   ``jd_ut1`` and ``jd_tt``, TEME to ECEF (and back) included. Pairs without
   TEME or ECEF, such as GCRF to LVLH, need no epochs.

.. cpp:function:: Vector3 convert_vector(const Vector3 &vector, Frame source, Frame target, const FrameContext &context = {})

   Convert a 3D vector from source frame to target frame.

.. cpp:function:: Vector3 ecef_to_geodetic(const Vector3 &position_ecef_m)

   Convert ECEF Cartesian coordinates (m) to WGS-84 geodetic latitude (deg), longitude (deg) and height above the ellipsoid (km).

.. cpp:function:: Vector3 gcrf_position_to_geodetic(const Vector3 &position_gcrf_m, double jd_ut1, double jd_tt, double xp = 0.0, double yp = 0.0)

   Convert GCRF position (m) to WGS-84 geodetic latitude (deg), longitude (deg) and height above the ellipsoid (km).
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: inertial_to_body_matrix(q: [f64; 4]) -> [[f64; 3]; 3]

   Compute the 3x3 direction cosine matrix from inertial to body frame.

.. describe:: body_to_inertial_matrix(q: [f64; 4]) -> [[f64; 3]; 3]

   Compute the 3x3 direction cosine matrix from body to inertial frame.

.. describe:: inertial_to_body(v: [f64; 3], q: [f64; 4]) -> [f64; 3]

   Rotate a 3D vector from inertial to body frame.

.. describe:: body_to_inertial(v: [f64; 3], q: [f64; 4]) -> [f64; 3]

   Rotate a 3D vector from body to inertial frame.

.. describe:: gcrf_to_lvlh_matrix(r: [f64; 3], v: [f64; 3]) -> [[f64; 3]; 3]

   Compute the 3x3 rotation matrix from GCRF to LVLH frame.

.. describe:: gcrf_to_ecef_matrix(jd_ut1: f64, jd_tt: f64, xp: f64, yp: f64) -> [[f64; 3]; 3]

   Compute the 3x3 rotation matrix from GCRF to ECEF (ITRF) frame.

.. describe:: ecef_to_geodetic(r_ecef: [f64; 3]) -> [f64; 3]

   Convert ECEF Cartesian coordinates (m) to WGS-84 geodetic latitude (deg), longitude (deg) and height above the ellipsoid (km).
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Conversions <../../python_reference/helpers/math/frames/conversions>
```

<!-- Python module pages: generated end -->
