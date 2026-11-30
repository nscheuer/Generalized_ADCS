Spacecraft Coordinate Frames
============================

We use three coordinate frames to describe spacecraft motion:

* :math:`\mathcal{I}` — inertial frame, fixed with the stars.
* :math:`\mathcal{B}` — spacecraft body frame.
* :math:`\mathcal{O}` — orbital frame.

Other frames, such as an Earth frame for Earth pointing, are introduced later.

The pictures below come from one GenADCS run: a 4 kg 3U CubeSat tumbling
slowly through one orbit at 500 km altitude and 45° inclination. The red,
green, and blue arrows are the :math:`x`, :math:`y`, and :math:`z` axes of
each frame.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_dynamics/coordinate_frames.py

      # save the figures
      python GenADCS/examples/learning_adcs/attitude_dynamics/coordinate_frames.py --save out

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. image:: ../_static/learning_adcs/attitude_dynamics/inertial_frame.png
   :alt: Earth with the inertial x, y and z axes drawn from its center, and the inclined orbit around it.
   :width: 70%
   :align: center

:math:`\mathcal{I}` is fixed relative to the distant stars. Its origin is at
Earth's center; GenADCS reports orbit positions and velocities in this frame.

.. image:: ../_static/learning_adcs/attitude_dynamics/body_frame.png
   :alt: Body axes drawn at eight points around the orbit. They point in different directions at each point because the spacecraft tumbles.
   :width: 70%
   :align: center

:math:`\mathcal{B}` is fixed relative to the satellite body. It turns with the
spacecraft, so at each point of the orbit it points somewhere else.

.. image:: ../_static/learning_adcs/attitude_dynamics/orbit_frame.png
   :alt: Orbit frame axes at eight points around the orbit. The blue z axis always points to Earth's center, and the red x axis always points along the orbit.
   :width: 70%
   :align: center

:math:`\mathcal{O}` has :math:`x` along-track, :math:`z` nadir, and :math:`y`
completing the right-handed frame. It turns once per orbit, keeping the same
directions relative to Earth and the flight path. This frame is also called
the local-vertical, local-horizontal (LVLH) frame.

Notation
--------

Several notation conventions are used across the literature. Here, a vector
superscript denotes the frame in which its components are expressed, and
:math:`\mathbf{R}_{\mathcal{B}\leftarrow\mathcal{I}}` maps components from
:math:`\mathcal{I}` to :math:`\mathcal{B}`. We often abbreviate this matrix as
:math:`\mathbf{R}_{\mathcal{B}\mathcal{I}}`.

Thus, the same vector expressed in the two frames is related by

.. math::

   \mathbf{v}^{\mathcal{B}}
   = \mathbf{R}_{\mathcal{B}\leftarrow\mathcal{I}}\,
     \mathbf{v}^{\mathcal{I}}.

Matrices chain from right to left:
:math:`\mathbf{R}_{\mathcal{B}\mathcal{O}}
= \mathbf{R}_{\mathcal{B}\mathcal{I}}\mathbf{R}_{\mathcal{O}\mathcal{I}}^{\mathsf T}`.

In GenADCS
----------

The attitude quaternion in a GenADCS state maps inertial components to body
components, so :math:`\mathbf{R}_{\mathcal{B}\mathcal{I}}` comes straight
from it. :math:`\mathbf{R}_{\mathcal{O}\mathcal{I}}` is built from the
position and velocity; its rows are the orbit-frame axes written in
:math:`\mathcal{I}`:

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_dynamics/coordinate_frames.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_dynamics/coordinate_frames.py
   :start-at: def R_BI(q):
   :end-before: # ---------------------------------------------------------------- figures

A quarter of the way around the orbit (:math:`t = 1420` s), the nadir vector
in each frame is

.. list-table::
   :header-rows: 1
   :widths: 20 40

   * - Frame
     - Nadir direction
   * - :math:`\mathcal{I}`
     - :math:`(0.0008, -0.7071, -0.7071)`
   * - :math:`\mathcal{O}`
     - :math:`(0, 0, 1)`, by definition
   * - :math:`\mathcal{B}`
     - :math:`(-0.4503, -0.5857, 0.6739)`

and :math:`\mathbf{R}_{\mathcal{B}\mathcal{O}}\,\mathbf{n}^{\mathcal{O}}`
matches :math:`\mathbf{n}^{\mathcal{B}}` to about :math:`10^{-16}`. The
Python, C++ and Rust backends print the same values.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   Ask for the position and velocity in ``ResultsFormat`` to get them on the
   result:

   .. code-block:: python

      resultsformat = ResultsFormat(satellite_position=True, satellite_velocity=True)
      run = result.satellites["sat_000"]
      run.satellite_position   # inertial position, m
      run.satellite_attitude   # quaternions, scalar first, inertial to body

   ``Quaternion(q).inertial_to_body(v)`` and ``Quaternion(q).body_to_inertial(v)``
   rotate a single vector without building the matrix.
