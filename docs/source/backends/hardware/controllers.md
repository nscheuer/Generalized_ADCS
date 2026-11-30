# Controllers

ADCS controllers compute actuator commands (reaction wheel torques and/or magnetorquer dipole moments) from the estimated state and pointing goal:

- **Detumbling / magnetic controllers**: `Bdot` ($\mathbf{m} = -k_B \dot{\mathbf{B}}$), `Bcross` ($\mathbf{m} = k (\boldsymbol{\omega} \times \mathbf{B}) / \|\mathbf{B}\|^2$), `MagSpin`, `Lovera`, `Wisniewski`.
- **Modular attitude controller** (`AttitudeController`): combines a `Feedback` law (e.g. `MRPFeedbackLinearization`), optional `Feedforward` (e.g. `Passthrough`), `Allocator` (`L2Allocator`, `LinftyAllocator`), and `Desaturation` (`HoganSchaubDesaturation`).

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.controller
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.attitude_controller
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.bdot
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.bcross
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.magspin
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.lovera
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.wisniewski
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: Controller

   Base class for ADCS controllers.

.. cpp:class:: AttitudeController

   Modular 3-axis attitude controller combining feedback, feedforward, allocation, and desaturation.

.. cpp:class:: Bdot

   B-dot magnetic detumbling controller.

.. cpp:class:: Bcross

   B-cross magnetic rate-damping controller.

.. cpp:class:: MagSpin

   Magnetic spin-stabilization controller.

.. cpp:class:: Lovera

   Lovera magnetic attitude controller.

.. cpp:class:: Wisniewski

   Wisniewski magnetic attitude controller.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: trait Controller

   Base trait for ADCS controllers.

.. describe:: struct AttitudeController

   Modular 3-axis attitude controller combining feedback, feedforward, allocation, and desaturation.

.. describe:: struct Bdot

   B-dot magnetic detumbling controller.

.. describe:: struct Bcross

   B-cross magnetic rate-damping controller.

.. describe:: struct MagSpin

   Magnetic spin-stabilization controller.

.. describe:: struct Lovera

   Lovera magnetic attitude controller.

.. describe:: struct Wisniewski

   Wisniewski magnetic attitude controller.
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Allocator <../python_reference/hardware/ADCS_subsystem/controllers/allocator/allocator>
L2allocator <../python_reference/hardware/ADCS_subsystem/controllers/allocator/l2allocator>
Linftyallocator <../python_reference/hardware/ADCS_subsystem/controllers/allocator/linftyallocator>
Attitude Controller <../python_reference/hardware/ADCS_subsystem/controllers/attitude_controller>
Bcross <../python_reference/hardware/ADCS_subsystem/controllers/bcross>
Bdot <../python_reference/hardware/ADCS_subsystem/controllers/bdot>
Controller <../python_reference/hardware/ADCS_subsystem/controllers/controller>
Desaturation <../python_reference/hardware/ADCS_subsystem/controllers/desaturation/desaturation>
Hoganschaubdesaturation <../python_reference/hardware/ADCS_subsystem/controllers/desaturation/hoganschaubdesaturation>
Feedback <../python_reference/hardware/ADCS_subsystem/controllers/feedback/feedback>
Mrpfeedbacklinearization <../python_reference/hardware/ADCS_subsystem/controllers/feedback/mrpfeedbacklinearization>
Feedforward <../python_reference/hardware/ADCS_subsystem/controllers/feedforward/feedforward>
Passthrough <../python_reference/hardware/ADCS_subsystem/controllers/feedforward/passthrough>
Lovera <../python_reference/hardware/ADCS_subsystem/controllers/lovera>
Magspin <../python_reference/hardware/ADCS_subsystem/controllers/magspin>
Runtime <../python_reference/hardware/ADCS_subsystem/controllers/runtime>
Wisniewski <../python_reference/hardware/ADCS_subsystem/controllers/wisniewski>
```

<!-- Python module pages: generated end -->
