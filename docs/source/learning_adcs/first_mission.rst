A First Mission
===============

This unit follows a mission from deployment through detumbling to ground-target pointing, using what the earlier units built. The examples are starting points for your own spacecraft model; the pointing example uses true attitude feedback and no disturbance torques, so it shows control error only.

After this unit you should be able to:

- Turn a launch provider's deployment interface requirements, such as a delayed activation window, into mission timeline parameters.
- Detumble a spacecraft with a B-dot controller and check the result across uncertain initial rates with Monte Carlo runs.
- Keep a boresight on a ground target during a communications pass with reaction wheels.

.. toctree::
   :maxdepth: 1

   launch_and_deployment
   detumbling
   mission_pointing
