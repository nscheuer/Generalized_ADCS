# Rotations & Sensor Kernels (`helpers.math.rotations`)

Attitude parameterization base helpers and compiled sensor-frame rotation kernels.

## Mathematical Model

For a unit quaternion $\mathbf{q} = [w, \mathbf{v}^T]^T$ with scalar $w$ and vector part $\mathbf{v} \in \mathbb{R}^3$, rotating a vector $\mathbf{r} \in \mathbb{R}^3$ is given by:

$$
\mathbf{r}' = \mathbf{r} + 2w(\mathbf{v} \times \mathbf{r}) + 2\,\mathbf{v} \times (\mathbf{v} \times \mathbf{r}).
$$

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
