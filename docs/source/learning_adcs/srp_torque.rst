SRP Torque
==========

.. raw:: html

   <video class="adcs-video" autoplay muted loop playsinline width="80%"
          aria-label="A 3U CubeSat flies from sunlight into Earth's shadow in the GenADCS 3-D viewer.">
     <source src="../_static/learning_adcs/disturbance_torques/srp_eclipse.mp4" type="video/mp4">
   </video>

Solar radiation pressure (SRP) is the push from sunlight on a spacecraft's
surfaces. This example follows a 3U spacecraft at 500 km from sunlight into
eclipse. The torque is small, a few nN m, and it switches off in Earth's
shadow.

For each sunlit face, GenADCS applies the force

.. math::

   \mathbf F = -P A \cos\theta
   \left[ (\eta_a + \eta_d)\,\hat{\mathbf s}
        + \left(2\eta_s\cos\theta + \tfrac23 \eta_d\right) \hat{\mathbf n} \right]

at the face center, where :math:`P \approx 4.5\ \mu\mathrm{Pa}` is the solar
pressure at 1 AU scaled by distance and by the illuminated fraction of the
Sun's disk, :math:`\hat{\mathbf s}` points toward the Sun,
:math:`\hat{\mathbf n}` is the face normal, :math:`\cos\theta =
\hat{\mathbf n}\cdot\hat{\mathbf s}`, and :math:`\eta_s`, :math:`\eta_d`, and
:math:`\eta_a` are the specular, diffuse, and absorbed fractions of the light.
The torque sums each moment arm crossed with its face force. See
:doc:`../backends/dynamics/srp_model`.

The 10 × 10 × 30 cm body holds a fixed inertial attitude at the start, with
its center of mass 2 cm from the geometric center along the long axis. SRP is
its only torque. The DE421 ephemeris gives the Sun's position, and the same
model gives the eclipse state.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/disturbance_torques/srp_torque.py

      # save the figure and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/disturbance_torques/srp_torque.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/disturbance_torques/srp_torque.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/disturbance_torques/srp_torque.py
   :start-at: # Six outward-facing panels
   :end-before: run = result.satellites

.. admonition:: Geometry tip
   :class: tutorial-tip

   Specify the specular reflection (``eta_s``), diffuse reflection
   (``eta_d``), and absorption (``eta_a``) fractions for each panel. They must
   sum to one.

   .. code-block:: python

      panel = SatellitePanel(position=(0.0, 0.0, 0.15), orientation=(0.0, 0.0, 0.0),
                             dimensions=(0.1, 0.1), eta_s=0.3, eta_d=0.3, eta_a=0.4)

External torque
---------------

The script records the SRP torque and the illuminated fraction
(``ResultsFormat(solar_radiation_torque=True, eclipse_state=True)``). In
sunlight, the torque magnitude stays between 4.24 and 4.37 nN m. The
spacecraft leaves full sunlight after 1010 s, crosses the penumbra (the
partial shadow) in less than 20 s, and is in full shadow by 1030 s
(17.2 min), where the torque is zero.

.. code-block:: python

   fig, _ = plot(result,
                 SRPTorquePlot(title="SRP torque (body frame)"),
                 EclipseStatePlot(title="Sunlight reaching the spacecraft"))

.. image:: ../_static/learning_adcs/disturbance_torques/srp_torque.png
   :alt: Top, SRP torque components of a few nN m that drop to zero at about 1030 s. Bottom, the illuminated fraction falls from one to zero at the same time.
   :width: 80%
   :align: center

.. admonition:: Tips and tricks
   :class: tutorial-tip

   The illuminated fraction runs from 0 (umbra) to 1 (full sunlight), with
   values in between in the penumbra:

   .. code-block:: python

      run = result.satellites["sat_000"]
      sunlit = run.eclipse_state[:, 0] == 1.0
      srp_torque = run.solar_radiation_torque   # N m, body frame
