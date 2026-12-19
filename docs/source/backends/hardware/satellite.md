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

(model-satellite)=
## Model satellite and truth satellite

`simulate(..., model_satellite=...)` (and `simulate_constellation(..., model_satellites=...)`) gives the flight software its own description of the hardware, as the estimated satellite did in GenADCS 0.2.2. It is an ordinary `Satellite` of the same backend. The plant always integrates the truth `satellite`, and its sensors sample the truth. Each attitude estimator can use a different model.

(model-satellite-replay)=
### Replaying a model satellite

Every replayable run records the hardware for each filter, including fixed
magnetic moments. `rerun()` restores these assignments. `to_inputs()` omits
`estimator_models` when all filters inherit the default. Otherwise it returns
a list of `(estimator, model)` pairs, or one list per constellation member.
An empty list means every filter inherits that member's default.
An explicit `(estimator, None)` selects the physical hardware.

The rebuilt estimator belongs to the new spacecraft. Use that estimator
when editing a run. A filter shared by several modes remains one filter.
Two distinct calibrations with equal settings remain separate. If you pass
the same plant twice in a list, each rebuilt member keeps its own plant
reference. Passing a single spacecraft for the whole fleet keeps it shared.

### Hardware used in flight software

- **Hardware assumptions** include total inertia, wheel axes and rotor inertias, wheel torque and magnetorquer dipole limits, and magnetorquer axes. Magnetic control laws use the model's mounting to interpret raw gyro and magnetometer readings.
- **Actuator limits** apply twice. The controller allocates using its model and the active hardware masks. The `commanded_wheel_torque` and `commanded_magnetic_dipole` records keep those requests. The plant then limits each wheel torque and each magnetic dipole to the actual device rating. For example, if the controller requests 20 µN·m from a 10 µN·m wheel, the command record shows 20 µN·m and the motor delivers at most 10 µN·m. Wheel momentum limits still apply.
- **Predicting actuator torque.** Attitude filters with `propagation="dynamics"` use the requested wheel torques and the selected onboard momentum. With [wheel encoders](actuators.md), the estimator converts measured speed using its own rotor inertias. Filters estimating inertia, residual dipole or external torque instead require ideal wheel momentum to infer delivered impulse. Both paths use the requested magnetic dipoles and the assumed magnetorquer axes.
- **Attitude filters** take their sensor mounting, misalignment, known bias, measurement noise $\mathbf{R}$, field of view, limits and `estimate_bias` flags from their model where applicable. An explicit estimator `inertia` or `control_noise` overrides the model defaults.
- **Orbit estimation.** The physical GNSS receivers supply the readings and determine which samples are available. `OrbitEKF` weights those readings with the GNSS noise covariance on `model_satellite`. Without a separate model it uses the plant's configured noise. In a Monte Carlo run the original design supplies this covariance by default.
- **Device order** must agree. Count, class and `name` must match for sensors, reaction wheels, magnetorquers and thrusters. Readings, commands and hardware masks address devices by position and name. A mismatch raises `ValueError`.
- **Flight software** always comes from the plant. This includes the controller, estimators, state machine, update period and OBC. The model's versions are ignored. Goals keep their own boresights.
- **Disturbance torques** are selected by each filter's `disturbance_torques` option. Prediction uses the model's panels and thruster geometry with the commanded firing schedule. A weak thruster can deliver less torque than the filter predicts. For a {ref}`fixed magnetic moment <fixed-magnetic-moment>`, use `with_model_dipole(model, vector)` or explicitly copy the dynamics setting with `with_model_dipole(model, dynamics)`. Monte Carlo keeps the original design moment by default. The environment, active masks and simulated wheel momenta still come from the run.

`model_satellite` sets the default for controllers, attitude estimators and the orbit filter. Pass `estimator_models` as a mapping or an iterable of `(estimator, model)` pairs to override it for individual estimators. Use the actual estimator object from `satellite.adcs.estimator` or an ADCS mode. A `None` override selects the plant, with its true sensor misalignment and bias. When a mode changes the active estimator, its measurement model, nominal inertia and actuator axes switch with it.

Hardware parameters and live readings are independent. The following example
assumes an attitude estimator, a known orbit and ideal wheel readings. See
{doc}`Onboard inputs <obc_subsystem>` for estimator-free operation.

```python
from GenADCS import OnboardInputs

result = simulate(
    satellite, environment, dynamics, state, solver,
    model_satellite=model,  # the controllers and every other estimator
    onboard_inputs=OnboardInputs(orbit="ideal", wheel_momentum="ideal"),
    estimator_models={safe_mode.estimator: coarse_model, fine_mode.estimator: None},
)
```

`simulate_constellation` accepts one shared model or one per spacecraft through `model_satellites`.
For individual filters, pass one `estimator_models` mapping or iterable of pairs per
spacecraft, in the same order as `states`. A member entry of `None` leaves its
default intact. A pair `(filter, None)` gives that filter its physical hardware.

```python
# The first satellite keeps its design. Only the second filter uses the calibration.
result = simulate_constellation(
    [first, second], environment, dynamics, states, solver,
    model_satellites=[design1, design2],
    estimator_models=[None, [(second.adcs.estimator, calibration)]],
)
```

Python constellation runs support one subsystem estimator per spacecraft.
A mode-specific estimator raises `NotImplementedError` there. C++ and Rust
also support filters attached to ADCS modes. For fleets with individual
overrides, each native worker integrates a whole spacecraft. Without
overrides the native coupled RK4 solver keeps its batched path.
The controller and orbit filter retain their spacecraft's default model.
The physical sensors always generate the readings.

Without either argument, flight software uses the plant parameters, except that attitude filters assume zero sensor misalignment and zero sensor bias. The simulated readings still contain both errors, so an uncalibrated sensor shifts the estimate. There are three ways to choose what the filters know:

| Call | Misalignment and bias assumed by the filters |
|---|---|
| `simulate(satellite, ...)` | Zero |
| `simulate(satellite, ..., model_satellite=satellite)` | The true values (bias at the start of the run) |
| `simulate(satellite, ..., model_satellite=model)` | The values configured on `model`, such as a calibration result |

For one filter only, use `estimator_models={filter: None}` for the true values or `{filter: model}` for your own. A saved run without per-filter overrides repeats any of the three choices in the table.

To study a 10% total inertia error in the Python backend, copy the plant and change only its inertia. The feedback-linearised controller uses the resulting bus inertia $\mathbf{J}_{\text{bus}}$ from the equation above. With fixed rotor inertias, the bus inertia need not scale by exactly 1.1.

```python
import copy
from GenADCS import OnboardInputs

model = copy.deepcopy(satellite)
model.geometry.inertia = 1.1 * satellite.geometry.inertia
result = simulate(
    satellite, environment, dynamics, state, solver,
    model_satellite=model,
    onboard_inputs=OnboardInputs(orbit="ideal", wheel_momentum="ideal"),
)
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
