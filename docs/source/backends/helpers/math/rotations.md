# Rotations & Sensor Kernels (`helpers.math.rotations`)

Attitude parameterization base helpers and compiled sensor-frame rotation kernels.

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

## Calling rotation helpers from Python

For the default classes, use `from GenADCS import DCM, Quaternion`.
For a specific backend, import `Quaternion` from its
`helpers.math.rotations` package and `DCM` from the `dcm` subpackage.
For example, the Rust bindings expose both classes.

```python
from GenADCS.backends.rust.helpers.math.rotations import Quaternion
from GenADCS.backends.rust.helpers.math.rotations.dcm import DCM
```

The `quaternion` subpackage exports `slerp`,
`rotation_vector_to_quaternion` and `quaternion_to_rotation_vector` on all
three backends. Only the Python backend also exports `multiply`,
`rotate_vector` and `quaternion_to_dcm` there under those names.
For quaternion objects on any backend, use `q.multiply(other)`,
`q.rotate(vector)` and `q.to_dcm()`.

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
.. cpp:namespace:: omni::rotations

.. note::
   See ``rotation_types.hpp`` for rotations. The sensor kernels in
   ``sensor_kernels.hpp`` use ``omni::hardware::sensors::kernels``.
```

:::

:::{tab-item} Rust
:sync: rust

Rust implements quaternions, direction cosine matrices, Rodrigues parameters
and modified Rodrigues parameters in `GenADCS/backends/rust/helpers/math/rotations`.
The Rust bindings do not expose a separate `rotations.sensor_kernels`
Python module.

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Parameter Base <../../python_reference/helpers/math/rotations/_parameter_base>
DCM <../../python_reference/helpers/math/rotations/dcm/dcm>
DCM Kernels <../../python_reference/helpers/math/rotations/dcm/kernels>
MRP Kernels <../../python_reference/helpers/math/rotations/mrp/kernels>
Modified Rodrigues Parameters <../../python_reference/helpers/math/rotations/mrp/modified_rodrigues_parameters>
Algebra <../../python_reference/helpers/math/rotations/quaternion/algebra>
Quaternion Conversions <../../python_reference/helpers/math/rotations/quaternion/conversions>
Interpolation <../../python_reference/helpers/math/rotations/quaternion/interpolation>
Quaternion <../../python_reference/helpers/math/rotations/quaternion/quaternion>
Rodrigues Kernels <../../python_reference/helpers/math/rotations/rodrigues/kernels>
Rodrigues Parameters <../../python_reference/helpers/math/rotations/rodrigues/rodrigues_parameters>
Sensor Kernels <../../python_reference/helpers/math/rotations/sensor_kernels>
```

<!-- Python module pages: generated end -->
