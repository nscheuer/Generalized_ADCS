Spacecraft Coordinate Frames
============================

We use three coordinate frames to describe spacecraft motion:

* :math:`\mathcal{I}` — inertial frame, fixed with the stars.
* :math:`\mathcal{B}` — spacecraft body frame.
* :math:`\mathcal{O}` — orbital frame.

Ground targets and the geomagnetic field are given in a fourth, Earth-fixed
frame (ECEF/ITRF): origin at Earth's center, :math:`z` along Earth's rotation
axis, :math:`x` through the Greenwich meridian. It rotates with Earth relative
to :math:`\mathcal{I}` at about :math:`7.29 \times 10^{-5}` rad/s.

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

:math:`\mathcal{I}` is GCRF, an Earth-centered inertial (ECI) frame: origin
at Earth's center of mass, axes aligned with the International Celestial
Reference Frame (ICRF), :math:`x` toward the mean equinox of J2000 and
:math:`z` toward the celestial pole. Its origin accelerates with Earth around
the Sun, so it is only quasi-inertial, but that does not matter for attitude
work. GenADCS reports orbit positions and velocities in this frame.

.. image:: ../_static/learning_adcs/attitude_dynamics/body_frame.png
   :alt: Body axes drawn at eight points around the orbit. They point in different directions at each point because the spacecraft tumbles.
   :width: 70%
   :align: center

:math:`\mathcal{B}` has its origin at the spacecraft's center of mass and its
axes fixed to the structure; they need not be the principal axes of inertia.
It turns with the spacecraft, so at each point of the orbit it points
somewhere else.

.. image:: ../_static/learning_adcs/attitude_dynamics/orbit_frame.png
   :alt: Orbit frame axes at eight points around the orbit. The blue z axis always points to Earth's center, and the red x axis always points along the orbit.
   :width: 70%
   :align: center

:math:`\mathcal{O}`, the along-track/nadir orbit frame of this lesson, has
:math:`x` along-track, :math:`z` nadir, and :math:`y` completing the
right-handed frame (minus the orbit normal). It turns once per orbit, keeping
the same directions relative to Earth and the flight path.

Orbit-frame conventions vary, and several of them are called
local-vertical, local-horizontal (LVLH). GenADCS's ``LVLH`` helpers
(``gcrf_to_lvlh_matrix`` and ``frame_rotation`` with ``"LVLH"``) return a
different one, the RSW-type frame: :math:`x` radial outward, :math:`y`
along-track, :math:`z` along the orbit normal. Check which convention a tool
uses before mixing them.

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

Rotation matrices are orthonormal, so the reverse rotation is the transpose,
:math:`\mathbf{R}_{\mathcal{I}\mathcal{O}}
= \mathbf{R}_{\mathcal{O}\mathcal{I}}^{-1}
= \mathbf{R}_{\mathcal{O}\mathcal{I}}^{\mathsf T}`, and matrices chain from
right to left:
:math:`\mathbf{R}_{\mathcal{B}\mathcal{O}}
= \mathbf{R}_{\mathcal{B}\mathcal{I}}\mathbf{R}_{\mathcal{I}\mathcal{O}}
= \mathbf{R}_{\mathcal{B}\mathcal{I}}\mathbf{R}_{\mathcal{O}\mathcal{I}}^{\mathsf T}`.

.. _learning-adcs-quaternions:

Quaternions
-----------

GenADCS stores attitude as a unit quaternion
:math:`\mathbf{q} = (q_W, q_X, q_Y, q_Z) = (s, \mathbf{v})`, scalar first,
with Hamilton's multiplication rule. It is
:math:`\mathbf{q}_{\mathcal{B}\leftarrow\mathcal{I}}`: it maps inertial
components to body components, through

.. math::

   \mathbf{R}_{\mathcal{B}\mathcal{I}} = \mathbf{R}(\mathbf{q})
   = (s^2 - \mathbf{v}\cdot\mathbf{v})\,\mathbf{I}_3
     + 2\,\mathbf{v}\mathbf{v}^{\mathsf T} + 2s\,[\mathbf{v}]_\times,

where :math:`[\mathbf{v}]_\times` is the cross-product matrix,
:math:`[\mathbf{v}]_\times\mathbf{a} = \mathbf{v}\times\mathbf{a}`.
A body rotated by :math:`+\theta` about the unit axis :math:`\hat{\mathbf{n}}`
(right-hand rule) from the inertial axes has

.. math::

   \mathbf{q} = \left(\cos\frac{\theta}{2},\;
   -\hat{\mathbf{n}}\sin\frac{\theta}{2}\right).

:math:`\mathbf{q}` and :math:`-\mathbf{q}` give the same
:math:`\mathbf{R}`, so they are the same attitude: the quaternion only
returns to its starting value after :math:`720°`. With the body rate
:math:`\boldsymbol{\omega} = \boldsymbol{\omega}^{\mathcal{B}}` in rad/s,
the quaternion changes as

.. math::

   \dot{\mathbf{q}} = -\tfrac{1}{2}
   \begin{bmatrix} 0 \\ \boldsymbol{\omega} \end{bmatrix} \otimes \mathbf{q}.

This is why a positive spin drives the vector part negative in the plots of
the next lessons: a spin at :math:`+5` °/s about body :math:`x` gives
:math:`\mathbf{q} = (\cos(\theta/2), -\sin(\theta/2), 0, 0)` with
:math:`\theta` growing, so over one :math:`360°` turn :math:`q_W` falls from
1 to :math:`-1` while :math:`q_X` goes from 0 to :math:`-1` and back to 0.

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

and, as an illustration of chaining,
:math:`\mathbf{R}_{\mathcal{B}\mathcal{O}}\,\mathbf{n}^{\mathcal{O}}`
matches :math:`\mathbf{n}^{\mathcal{B}}` to about :math:`10^{-16}`. That
agreement holds by construction (both sides are the same product of
matrices), so it only shows floating-point rounding, not an independent
check of the simulation. The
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
