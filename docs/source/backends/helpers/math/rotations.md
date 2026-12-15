# Rotations & Sensor Kernels (`helpers.math.rotations`)

Attitude parameterization base helpers and compiled sensor-frame rotation kernels.

## Rotation inputs in Python

For all three backends, pass a flat vector of shape `(3,)` to
`from_axis_angle`, `from_rotation_vector` and `rotation_vector_to_quaternion`.
Use a flat scalar-first quaternion of shape `(4,)` for
`quaternion_to_rotation_vector`. If a C++ backend script passes a NumPy
column of shape `(3, 1)` or `(4, 1)`, select `column[:, 0]` first.
Norms must be finite. Invalid numeric vector shapes raise `ValueError`. A zero rotation vector
gives the identity, while a rotation axis must be nonzero.

## Mathematical Model

For a unit quaternion $\mathbf{q} = [w, \mathbf{v}^T]^T$ with scalar $w$ and vector part $\mathbf{v} \in \mathbb{R}^3$, rotating a vector $\mathbf{r} \in \mathbb{R}^3$ is given by:

$$
\mathbf{r}' = \mathbf{r} + 2w(\mathbf{v} \times \mathbf{r}) + 2\,\mathbf{v} \times (\mathbf{v} \times \mathbf{r}).
$$

:::{note}
**Sign conventions of the attitude parameters.**

- The stored attitude quaternion is body-from-inertial (`q_body_from_gcrf`), Hamilton, scalar first: with $\mathbf{r}$ the inertial components of a vector, $\mathbf{r}'$ above are its body components, and `quaternion_to_dcm(q)` is the inertial-to-body matrix.
- `MRPPlot` and the `MRPFeedbackLinearized` controller use $\boldsymbol{\sigma} = -\mathrm{MRP}(\mathbf{q})$. This is the MRP of the body relative to the inertial frame, $\boldsymbol{\sigma} = \mathbf{e}\tan(\Phi/4)$, the same quantity as `sigma_BN` in [Basilisk](https://avslab.github.io/basilisk/Support/Developer/CodingGuidlines.html); it satisfies $\dot{\boldsymbol{\sigma}} = \tfrac{1}{4} B(\boldsymbol{\sigma})\,\boldsymbol{\omega}$. `RodriguezPlot` likewise plots $-\mathbf{v}/w$.
- The library conversions `quaternion_to_mrp` / `Modified_Rodriguez_Parameters.from_quaternion` and `quaternion_to_rodrigues` return the parameters of the stored quaternion itself, $\mathbf{v}/(1+w)$ and $\mathbf{v}/w$. These have the opposite sign: they are the parameters of the inverse attitude (inertial relative to body).
- The library conversions are self-consistent: `mrp_to_quaternion(quaternion_to_mrp(q))` and `rodrigues_to_quaternion(quaternion_to_rodrigues(q))` return `q` (up to the overall sign of the quaternion).
- `quaternion_to_euler321` and `EulerAnglePlot` return the 3-2-1 angles of the body relative to the inertial frame ([derivatives](derivatives.md)).
:::

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.helpers.math.rotations._parameter_base
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.helpers.math.rotations.sensor_kernels
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::math::rotations

.. note::
   C++ rotation types and sensor kernels are defined in ``rotation_types.hpp``, ``_parameter_base.hpp``, and ``sensor_kernels.hpp``.
```

:::

:::{tab-item} Rust
:sync: rust

*No Rust implementation for this module.*

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Parameter Base <../../python_reference/helpers/math/rotations/_parameter_base>
DCM <../../python_reference/helpers/math/rotations/dcm/dcm>
Kernels <../../python_reference/helpers/math/rotations/dcm/kernels>
Kernels <../../python_reference/helpers/math/rotations/mrp/kernels>
Modified Rodrigues Parameters <../../python_reference/helpers/math/rotations/mrp/modified_rodrigues_parameters>
Algebra <../../python_reference/helpers/math/rotations/quaternion/algebra>
Conversions <../../python_reference/helpers/math/rotations/quaternion/conversions>
Interpolation <../../python_reference/helpers/math/rotations/quaternion/interpolation>
Quaternion <../../python_reference/helpers/math/rotations/quaternion/quaternion>
Kernels <../../python_reference/helpers/math/rotations/rodrigues/kernels>
Rodrigues Parameters <../../python_reference/helpers/math/rotations/rodrigues/rodrigues_parameters>
Sensor Kernels <../../python_reference/helpers/math/rotations/sensor_kernels>
```

<!-- Python module pages: generated end -->
