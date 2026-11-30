Magnetometer
============

A triad of magnetometers measures the local magnetic field in body
coordinates. The GenADCS ``Magnetometer`` (:doc:`../backends/hardware/sensors`)
rotates the model field (IGRF-14 or CHAOS-8) into sensor axes and adds a
constant ``bias`` and white ``noise``, both in tesla. Compare the slow orbital
variation with the much faster variation caused by spacecraft rotation.

The example flies a 3U CubeSat in a 500 km, 51.6° orbit, with a magnetometer
that has 100 nT of white noise per axis:

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_sensors/magnetometers.py

      # save the figures and 3-D replays, and render the videos
      python GenADCS/examples/learning_adcs/attitude_sensors/magnetometers.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_sensors/magnetometers.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_sensors/magnetometers.py
   :start-at: magnetometer = Magnetometer(
   :end-before: def field_figure

Stable attitude
---------------

.. raw:: html

   <video class="adcs-video" autoplay muted loop playsinline width="80%"
          aria-label="A CubeSat with a fixed inertial attitude travelling once around Earth, seen from far away.">
     <source src="../_static/learning_adcs/attitude_sensors/magnetometer_stable.mp4" type="video/mp4">
   </video>

First the spacecraft holds a fixed inertial attitude for one orbit
(95 minutes):

.. code-block:: python

   stable = run(rates=(0.0, 0.0, 0.0), tf=5_700.0, dt=10.0, n=2)

.. image:: ../_static/learning_adcs/attitude_sensors/magnetometer_stable.png
   :alt: Body-frame magnetic field components swing between about minus 40 and plus 34 microtesla over one orbit, while the field magnitude varies between 21 and 48 microtesla.
   :width: 100%

The field changes as the satellite moves through Earth's magnetic field, even
while its inertial attitude is fixed. Its strength varies between 21.2 and
48.1 µT along this orbit, roughly twice as strong at high latitude as near
the equator. The fastest change in the body-frame field is 94 nT/s. The
100 nT noise is too small to see at this scale; the standard deviation of
(reading − clean) is 100 nT.

Tumbling attitude
-----------------

.. raw:: html

   <video class="adcs-video" autoplay muted loop playsinline width="80%"
          aria-label="A 3U CubeSat tumbling near its intermediate inertia axis, in the GenADCS 3-D viewer.">
     <source src="../_static/learning_adcs/attitude_sensors/magnetometer_tumbling.mp4" type="video/mp4">
   </video>

Next the same spacecraft tumbles near its intermediate axis, as in the
:doc:`Dzhanibekov effect lesson <dzhanibekov_effect>`, for three minutes:

.. code-block:: python

   tumble = run(rates=np.deg2rad((3.5, -3.5, 0.1)), tf=180.0, dt=0.05, n=20)

.. image:: ../_static/learning_adcs/attitude_sensors/magnetometer_tumbling.png
   :alt: During the tumble the body-frame field components swing between about minus 23 and plus 23 microtesla within tens of seconds, while the field magnitude rises slowly from 21.2 to 23.6 microtesla.
   :width: 100%

The components now swing through their whole range in less than a minute,
and the fastest change is 2624 nT/s, 28 times faster than in the stable
case. The magnitude, which does not depend on attitude, still changes only
slowly, from 21.2 to 23.6 µT.

The rapid body-frame change is related to
:math:`\boldsymbol{\omega}\times \mathbf{B}`:

.. math::

   \dot{\mathbf B}^{\mathcal B} \approx -\boldsymbol\omega \times \mathbf B^{\mathcal B}

when the spin is much faster than the orbital field change. This gives
information about the rate perpendicular to :math:`\mathbf{B}` only; it does
not recover the full angular rate. The B-dot controller (``BDot``,
:doc:`../backends/hardware/controllers`) uses this measured field derivative
to detumble a spacecraft; see :doc:`detumbling`.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - A magnetometer needs a field model: ``Environment(magnetic_field=IGRF14())``.
   - Record it with ``ResultsFormat(magnetometer_clean=True,
     magnetometer_reading=True)``, in tesla and sensor axes.
     ``MagnetometerPlot()`` plots both.
   - ``ResultsFormat(magnetic_field=True)`` records the model field in
     inertial axes, independent of any sensor.
