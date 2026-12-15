# Satellite

The top-level `Satellite` container binds together the spacecraft structural geometry $G$, the Attitude Determination and Control System (ADCS) subsystem, an optional On-Board Computer (OBC) subsystem, and the spacecraft mode state machine.

## Mathematical Model

The `Satellite` mass properties are encapsulated in its `geometry` (`SatelliteGeometry`), which defines the composite mass $m$, center of mass $\mathbf{r}_{\text{cm}}$, and body-frame inertia tensor $\mathbf{J} \in \mathbb{R}^{3 \times 3}$ assembled from rigid subcomponents $k$ with masses $m_k$, component centers of mass $\mathbf{c}_k$, and local CoM inertia tensors $\mathbf{J}_{\text{cm}, k}$:

$$
m = \sum_k m_k, \qquad \mathbf{r}_{\text{cm}} = \frac{1}{m} \sum_k m_k \mathbf{c}_k, \qquad \mathbf{J} = \sum_k \left[ \mathbf{J}_{\text{cm}, k} + m_k \left( \|\mathbf{d}_k\|_2^2 \mathbf{I}_3 - \mathbf{d}_k \mathbf{d}_k^T \right) \right]
$$

where $\mathbf{d}_k = \mathbf{c}_k - \mathbf{r}_{\text{cm}}$. When the ADCS subsystem includes reaction wheels with unit spin axes $\hat{\mathbf{a}}_w$ and rotor axial inertias $I_w$, the bus inertia tensor (excluding rotor spin axes) used in the rotational dynamics solve is:

$$
\mathbf{J}_{\text{bus}} = \mathbf{J} - \sum_w I_w \, \hat{\mathbf{a}}_w \hat{\mathbf{a}}_w^T
$$

(model-satellite)=
## Model satellite and truth satellite

`simulate(..., model_satellite=...)` (and `simulate_constellation(..., model_satellites=...)`) gives the flight software its own description of the hardware, as the estimated satellite did in GenADCS 0.2.2. It is an ordinary `Satellite` of the same backend. The plant always integrates the truth `satellite`, and its sensors sample the truth. The controllers, allocators and estimator use the model:

- **May differ:** `geometry` (the inertia; for a filter without its own `inertia=` it is the nominal inertia), each reaction wheel's `orientation`, `rotational_inertia` and `max_torque`, each magnetorquer's `orientation` and `max_dipole`, and each sensor's `orientation`, `misalignment`, `bias` (the filter's known bias), noise (the filter's $\mathbf{R}$), limits, field of view and `estimate_bias`.
- **Must match:** the number, order, class and `name` of the sensors, reaction wheels, magnetorquers and thrusters. Readings, commands and state-machine hardware masks address devices by position and name, so `simulate` raises `ValueError` naming the first device that differs.
- **Ignored on the model:** `adcs.controller`, `estimator`, `state_machine`, `N` and `obc`. The flight software always comes from the truth satellite, so a `copy.deepcopy(satellite)` with a few changed parameters is a valid model.
- **Not modelled:** disturbance torques live in `DynamicsConfig`, not on the satellite, so the controller and the plain filters do not see them either way. Goals keep their own boresights.

Each estimator owns its model. `model_satellite` is the model of the controllers and of every estimator. `estimator_models` gives single estimators another one: a mapping, or `(estimator, model)` pairs, that names `adcs.estimator` or the `estimator` of an ADCS mode by the object itself. A `None` model is the truth satellite. When the state machine switches estimators, the measurement models, the nominal inertia and the actuator axes switch with them.

```python
result = simulate(
    satellite, environment, dynamics, state, solver,
    model_satellite=model,  # the controllers and every other estimator
    estimator_models={safe_mode.estimator: coarse_model, fine_mode.estimator: None},
)
```

`simulate_constellation` takes one model per spacecraft (`model_satellites`) and has no per-estimator models.

Without a model, the flight software sees the truth satellite exactly as before (bit-identical results). With a model, the feedback-linearised controller cancels $\boldsymbol{\omega} \times \mathbf{H}$ and scales its command with the model's $\mathbf{J}_{\text{bus}}$, so a 10 % inertia error scales the closed-loop gains by 1.1.

```python
model = copy.deepcopy(satellite)
model.geometry = SatelliteGeometry(mass, 1.1 * inertia)  # the controller believes +10 %
result = simulate(satellite, environment, dynamics, state, solver, model_satellite=model)
```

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
