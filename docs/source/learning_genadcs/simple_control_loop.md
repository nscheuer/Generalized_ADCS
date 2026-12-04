# Simple control loop

Every satellite attitude and orbit control system follows the same closed
feedback loop. At each cycle, the spacecraft senses its environment, estimates
its state, decides what it should be doing, computes actuator commands, and
moves under the resulting torques and forces.

```{image} /_static/diagrams/simple_control_loop-light.svg
:class: only-light
:alt: Closed control loop: Environment feeds Sensors, which feed Estimator, which feeds State Machine and Controller, which drives Actuators, which act through Dynamics to update the Environment state.
```

```{image} /_static/diagrams/simple_control_loop-dark.svg
:class: only-dark
:alt: Closed control loop: Environment feeds Sensors, which feed Estimator, which feeds State Machine and Controller, which drives Actuators, which act through Dynamics to update the Environment state.
```

## The seven stages

1. **Environment** — the physical world around the spacecraft: gravity,
   atmosphere, geomagnetic field, and Sun/planetary positions.
2. **Sensors** — magnetometers, gyroscopes, sun sensors, and star trackers
   measure the true state and local fields, adding noise, bias, and occlusion.
3. **Estimator** — filters noisy sensor readings into a clean estimate of the
   spacecraft's attitude and angular rate (and optionally sensor biases or
   inertia).
4. **State Machine** — tracks mission phase and faults, selecting the active
   mode, pointing goal, and which sensors and actuators are powered on.
5. **Controller** — compares the estimated state against the pointing goal and
   computes desired control torques or magnetic dipoles.
6. **Actuators** — reaction wheels, magnetorquers, and thrusters convert
   commands into physical torques and forces on the spacecraft body.
7. **Dynamics** — integrates the equations of motion under actuator and
   environmental forces and torques, updating the spacecraft's orbit and
   attitude in the environment for the next cycle.

To see how GenADCS implements this loop with multi-rate clocks, state
machines, hardware masks, and coupled or split propagators, continue to
{doc}`simulation_loop`.
