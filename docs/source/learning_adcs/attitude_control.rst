Attitude Control
================

A controller turns a pointing goal into actuator commands. This unit starts with reaction-wheel PD control, defines what it means to point, then handles harder cases: magnetorquers alone, fewer actuators than axes, and wheels that slowly fill with momentum.

After this unit you should be able to:

- Slew a spacecraft with reaction wheels using PD feedback with gyroscopic compensation.
- Distinguish three-axis goals from single-axis (boresight) goals, and track targets that move with the Earth, such as a ground coordinate or nadir.
- Explain how magnetorquer-only control uses the rotation of the magnetic field over an orbit to reach every axis.
- Describe an underactuated design with three magnetorquers and one reaction wheel.
- Explain why disturbance torques accumulate reaction-wheel momentum, and how magnetorquers can dump it continuously.

.. toctree::
   :maxdepth: 1

   reaction_wheel_pd_control
   pointing_goals
   earth_relative_goals
   magnetorquer_only_control
   underactuated_control
   momentum_accumulation
   momentum_dumping
