# Satellite

The top-level `Satellite` container binds together the spacecraft structural geometry $G$, the Attitude Determination and Control System (ADCS) subsystem, an optional On-Board Computer (OBC) subsystem, and the spacecraft mode state machine.

## Mathematical Model

Pass the total mass $m$, center of mass $\mathbf{r}_{\text{cm}}$, and body-frame inertia $\mathbf{J}$ about that center to `SatelliteGeometry`. When starting from individual components $k$, compute these inputs before constructing the geometry. For component masses $m_k$, centers $\mathbf{c}_k$ and inertias $\mathbf{J}_{\text{cm}, k}$ about those centers in body axes, the parallel-axis theorem gives

$$
m = \sum_k m_k, \qquad \mathbf{r}_{\text{cm}} = \frac{1}{m} \sum_k m_k \mathbf{c}_k, \qquad \mathbf{J} = \sum_k \left[ \mathbf{J}_{\text{cm}, k} + m_k \left( \|\mathbf{d}_k\|_2^2 \mathbf{I}_3 - \mathbf{d}_k \mathbf{d}_k^T \right) \right]
$$

where $\mathbf{d}_k = \mathbf{c}_k - \mathbf{r}_{\text{cm}}$. When the ADCS subsystem includes reaction wheels with unit spin axes $\hat{\mathbf{a}}_w$ and rotor axial inertias $I_w$, the bus inertia tensor (excluding rotor spin axes) used in the rotational dynamics solve is:

$$
\mathbf{J}_{\text{bus}} = \mathbf{J} - \sum_w I_w \, \hat{\mathbf{a}}_w \hat{\mathbf{a}}_w^T
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.satellite
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware

.. cpp:struct:: Satellite

   Top-level satellite hardware configuration binding geometry, ADCS, OBC, and state machine.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct Satellite<G, A, S>

   Satellite configuration containing geometry, ADCS, and state-machine values.

   :field geometry: Structural geometry and mass properties.
   :field adcs: ADCS subsystem configuration.
   :field state_machine: Spacecraft mode state machine.

.. describe:: fn Satellite::new(geometry: G, adcs: A, state_machine: S) -> Self

   Construct a new ``Satellite`` from geometry, ADCS, and state-machine components.

.. describe:: fn Satellite::into_parts(self) -> (G, A, S)

   Decompose the satellite into ``(geometry, adcs, state_machine)``.
```

:::

::::
