# Coupled Propagators

Coupled 6-DOF propagators integrate the full translational and rotational state simultaneously—including gravitational, aerodynamic, solar radiation pressure, and magnetic perturbations—using either fixed-step RK4 or adaptive 8th-order Dormand-Prince (DOP853).

`integrate()` and `step()` run the dynamics only, on every backend. Sensors, estimators, controllers and operating modes run in `simulate()`.

Repeated calls to `CoupledRK4Propagator.step()` reuse the prepared dynamics
only while you pass the same satellite, environment and dynamics objects.
Replacing any one of them rebuilds the runtime on the next step. If you edit
an input in place, call `propagator.reset_runtime()` before stepping again.
This also releases the propagator's references to the three cached objects.

## Mathematical Model

The coupled state vector $\mathbf{y} = [\mathbf{q}^T, \boldsymbol{\omega}^T, \mathbf{r}^T, \mathbf{v}^T, \mathbf{h}_w^T]^T$ evolves according to:

$$\dot{\mathbf{q}} = -\frac{1}{2}\begin{bmatrix}0 \\ \boldsymbol{\omega}\end{bmatrix} \otimes \mathbf{q}, \qquad \mathbf{J}_{\text{bus}}\dot{\boldsymbol{\omega}} = \boldsymbol{\tau}_{\text{ext}}(\mathbf{y}, t) + \sum_w u_w \hat{\mathbf{a}}_w - \boldsymbol{\omega} \times \Big(\mathbf{J}\boldsymbol{\omega} + \sum_w h_w \hat{\mathbf{a}}_w\Big),$$

$$\dot{\mathbf{r}} = \mathbf{v}, \qquad \dot{\mathbf{v}} = \mathbf{a}_{\text{grav}}(\mathbf{r}, \mathbf{q}, t) + \mathbf{a}_{\text{pert}}(\mathbf{y}, t), \qquad \dot{h}_w = -u_w - I_w\,\hat{\mathbf{a}}_w \cdot \dot{\boldsymbol{\omega}}.$$

The wheel terms are as in [Attitude Propagators](attitude_propagators.md), with $\mathbf{J}_{\text{bus}} = \mathbf{J} - \sum_w I_w \hat{\mathbf{a}}_w \hat{\mathbf{a}}_w^T$ and $u_w$ the torque wheel $w$ applies to the body. Here $\mathbf{q} = \mathbf{q}_{\mathcal{B}\leftarrow\mathcal{I}}$ is the scalar-first Hamilton quaternion that maps inertial components to body components, and $\boldsymbol{\omega}$ is the body rate expressed in the body frame; equivalently $\dot{\mathbf{q}} = \tfrac{1}{2}\,\mathbf{q} \otimes [0;\, -\boldsymbol{\omega}^{\mathcal{I}}]$.

RK4 uses four stages per fixed step. DOP853 uses twelve stages to
propose a step and evaluates one more derivative at the candidate state.

(dop853-error-control)=
## DOP853 error control

Let $h$ be the trial step in seconds, $n$ the number of state components
(including wheel momenta), and $K_j$ the stage derivatives, with $K_0$
the initial derivative and $K_{12}$ the derivative at the candidate
$y^+$. The candidate includes quaternion normalization and wheel momentum
projection. For the embedded fifth- and third-order coefficient vectors
$E^{(5)}$ and $E^{(3)}$, compute

$$
s_i = \mathrm{atol}_i + \mathrm{rtol}\max(|y_i|, |y_i^+|),\qquad
S_p = \sum_{i=1}^{n}\left(
\frac{\sum_{j=0}^{12}E^{(p)}_j K_{j,i}}{s_i}
\right)^2,\quad p\in\{5,3\}.
$$

The dimensionless error estimate combines both sums.

$$
\mathrm{err} =
\frac{|h| S_5}{\sqrt{n(S_5 + 0.01 S_3)}}.
$$

When both sums vanish, the error is zero. The solver accepts a trial
when $\mathrm{err}\leq 1$. This is a local test over the whole state.
Individual components and the final trajectory can exceed their tolerance
scales.

Each coupled DOP853 integration allows up to 2,147,483,647 trial steps.
Both accepted and rejected steps count. Recording a result, updating a
controller or refreshing the progress bar leaves the remaining count
unchanged. A further attempt raises `ValueError` with the message
`DOP853 exceeded maximum trials`. Each new integration starts with the
full allowance.

A wheel reaching its momentum limit is an event. The solver shortens the
step to approach the predicted crossing, moves the wheel onto its limit
within tolerance, and transfers the momentum difference to the body.
The next step starts with the wheel held.

(dop853-recording)=
## DOP853 recording times and accuracy

In `simulate()`, `dt` sets the first proposed step and the base clock.
The default `max_step` equals `dt`. For example, to save every ten
minutes and limit steps to one minute, use

```python
propagator = CoupledDOP853Propagator(dt=60.0)
output = ResultsFormat(N=10, satellite_position=True)
```

Set `max_step` above `dt` to allow longer steps. Pass `np.inf` for
unrestricted adaptive growth. This is especially useful when a very short
base clock defines the timing of a much slower controller. A 10 µs clock
with a one-second controller period allows at most 10 µs per step by default.
If the physics allows one-second steps, use
`CoupledDOP853Propagator(dt=1e-5, max_step=1.0)` and check convergence
with `max_step=0.5`. The tolerance test and physical events still limit each
step. For example, noise refreshed every 10 µs still forces a stop every
10 µs. Increasing the recording interval alone never relaxes these limits.

### How recording works

For output times inside an accepted step, the solver evaluates the
[seventh-degree DOP853 interpolant](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html).
The first interior sample requires three additional derivative evaluations.
Further samples in that step reuse the same polynomial. The interpolated
quaternion is normalized. Wheel momentum is projected to its limits.
The simulation advances from the accepted state, so changing only
`ResultsFormat.N` leaves the trajectory unchanged.

ADCS and OBC ticks, held disturbance changes and wheel saturation remain
integration boundaries. An interior sample sees the held command.
A sample exactly on a control tick records the updated command once.
The solver never feeds an interpolated output row back to the controller.

### Checking accuracy

In a 30-day circular two-body test at 7,000 km radius, `dt=60`,
`rtol=1e-9` and `atol=1e-12`, a 60-second cap gave about 1.3 cm final
position error. With `max_step=np.inf`, the error was about 576 m.
Both results were independent of reporting intervals of 60, 120, 300
and 600 seconds. The tolerance test controls local error. To check
accumulated error, repeat the run with a smaller cap and tighter tolerances
and compare against an independent reference at common times.


## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.propagation.coupled_propagators.coupled_rk4_propagator
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.propagation.coupled_propagators.coupled_dop853_propagator
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::propagation

.. cpp:class:: Trajectory

   Coupled integration output containing elapsed times (s) and state vectors.

.. cpp:function:: Vector rk4_step(const Vector &y, double epoch_jd, double dt, const Runtime &p)

   Advance coupled 6-DOF state by one fixed RK4 step.

.. cpp:function:: std::tuple<Vector, Vector, double> dop853_attempt(const Vector &y, const Vector &f, double jd, double h, const Runtime &p, double rtol, const Vector &atol)

   Supply the derivative ``f`` at ``(y, jd)``, a trial step ``h`` in seconds
   and one absolute tolerance per state component. Returns
   ``(candidate, endpoint_derivative, error_norm)``.

.. cpp:function:: Trajectory integrate_rk4(Vector initial, double epoch_jd, double dt, double tf, const Runtime &runtime, const Progress &progress, std::size_t record_every, const Observer &observer = {}, const SignalCheck &signal_check = {})

   Integrate coupled 6-DOF dynamics with fixed-step RK4.

.. cpp:function:: Trajectory integrate_dop853(Vector initial, double epoch_jd, double dt, double tf, const Runtime &runtime, double rtol, Vector atol, double max_step, double min_step, const Progress &progress, std::size_t record_every, const Observer &observer = {}, const SignalCheck &signal_check = {})

   Integrate coupled 6-DOF dynamics with adaptive DOP853.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: fn rk4_vec(y: &[f64], jd: f64, dt: f64, p: &Runtime) -> Result<Vec<f64>, String>

   Advance coupled 6-DOF state by one fixed RK4 step.

.. describe:: fn dop853_vec(y: &[f64], f: &[f64], jd: f64, h: f64, p: &Runtime, rtol: f64, atol: &[f64]) -> Result<(Vec<f64>, Vec<f64>, f64), String>

   Supply the derivative ``f`` at ``(y, jd)``, a trial step ``h`` in seconds
   and one absolute tolerance per state component. On success the tuple is
   ``(candidate, endpoint_derivative, error_norm)``.

.. describe:: enum IntegrationError<E>

   Error returned by native Rust coupled integrators.
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Coupled Dynamics <../python_reference/propagation/coupled_propagators/_coupled_dynamics>
Dop853 Coefficients <../python_reference/propagation/coupled_propagators/_dop853_coefficients>
State Layout <../python_reference/propagation/coupled_propagators/_state_layout>
Coupled Dop853 Propagator <../python_reference/propagation/coupled_propagators/coupled_dop853_propagator>
Coupled Rk4 Propagator <../python_reference/propagation/coupled_propagators/coupled_rk4_propagator>
```

<!-- Python module pages: generated end -->
