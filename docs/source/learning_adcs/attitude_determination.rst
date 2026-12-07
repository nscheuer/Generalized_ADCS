Attitude Determination
======================

The previous page showed six Sun sensor readings, three gyro readings, and
three magnetic field readings. Here, the same satellite uses the Sun and
magnetic field to determine its attitude with **TRIAD** (Black, 1964
[#black]_).

The Sun sensors give the direction to the Sun in the satellite's body frame:
because opposite faces see opposite halves of the sky, the differences
(+x) − (−x), (+y) − (−y) and (+z) − (−z) point toward the Sun. The
magnetometer gives the magnetic field direction in that frame. The orbit and
field models supply both directions in the inertial frame; in this
simulation the recorded ``relative_sun_vector`` and ``magnetic_field`` play
that role. These references are exact here. A real spacecraft's are not: the
field model, orbit and ephemeris all have errors, Earth's albedo adds to the
Sun sensor readings, sensors are misaligned, and the spacecraft's own
magnetic fields disturb the magnetometer. None of these are modelled on this
page.

TRIAD builds a set of three perpendicular axes from each pair of directions,
then finds the rotation that aligns the two sets. With body directions
:math:`\mathbf b_1, \mathbf b_2` and the matching inertial directions
:math:`\mathbf r_1, \mathbf r_2`:

.. math::

   \mathbf t_1 = \mathbf b_1, \quad
   \mathbf t_2 = \frac{\mathbf b_1 \times \mathbf b_2}{\lVert \mathbf b_1 \times \mathbf b_2 \rVert}, \quad
   \mathbf t_3 = \mathbf t_1 \times \mathbf t_2,

and the same for :math:`\mathbf r_1, \mathbf r_2`. The attitude matrix that
maps inertial vectors into the body frame is then

.. math::

   A = \begin{bmatrix} \mathbf t_1^{b} & \mathbf t_2^{b} & \mathbf t_3^{b} \end{bmatrix}
       \begin{bmatrix} \mathbf t_1^{r} & \mathbf t_2^{r} & \mathbf t_3^{r} \end{bmatrix}^{T}.

TRIAD trusts the first direction completely and uses the second only to fix
the rotation about it, so the more accurate measurement goes first. The
error about the first direction grows roughly as
:math:`\sigma_2 / \sin\theta_{12}`, where :math:`\sigma_2` is the noise on
the second direction and :math:`\theta_{12}` the angle between the two
(Shuster and Oh, 1981 [#shuster]_), so the accuracy degrades quickly below
about 20 to 30° of separation. The directions must not be parallel, and the Sun must be visible. The gyro
readings provide angular rate, but TRIAD does not need them for a single
attitude solution. GenADCS 0.3.0 has no TRIAD function, so the script
writes it out in a few lines of NumPy.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_estimation/attitude_determination.py

      # save the figure
      python GenADCS/examples/learning_adcs/attitude_estimation/attitude_determination.py --save out

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

The spacecraft, sensors and orbit are the same as on :doc:`why_filter`. After
the run, TRIAD is applied to every 10 s sample:

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_estimation/attitude_determination.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_estimation/attitude_determination.py
   :start-at: def unit(v):
   :end-before: times, errors = np.array

The plot shows the angle between the TRIAD result and the simulated attitude.
Over these 10 minutes the Sun and the field are 44 to 62° apart, so TRIAD has
a solution at all 61 samples. The error is 4.7° on average (median 4.2°) and
reaches 10.8°. Because the references are exact, these are noise-only lower
bounds. Each solution uses one instant's noisy readings and nothing
else, so the error jumps from sample to sample. The gyros have a fixed bias,
but TRIAD uses only the Sun and magnetic measurements, so the gyro bias does
not affect this particular solution. In a real spacecraft, the simulated
attitude would not be known; it is used here only to check the result.

.. image:: ../_static/learning_adcs/attitude_estimation/attitude_determination.png
   :alt: TRIAD attitude error over 600 s, jumping between about 1 and 11 degrees from one 10 s sample to the next.
   :width: 100%

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - Attitude quaternions in GenADCS are scalar first and map inertial
     vectors into the body frame:
     ``quaternion_to_dcm(q) @ r_inertial`` is the body-frame vector, as in
     the script. ``dcm_to_quaternion`` goes the other way. Both are in
     ``GenADCS.backends.python.helpers.math.rotations.quaternion.conversions``.
   - Record the reference directions with
     ``ResultsFormat(relative_sun_vector=True, magnetic_field=True)``. Both are
     inertial; the Sun vector is in meters and the field in tesla.
   - Further reading is listed on the
     :doc:`citations page <../contributing/citations>`.

.. [#black] H. D. Black, "A Passive System for Determining the Attitude of a
   Satellite," *AIAA Journal* 2(7):1350–1351, 1964.
   `doi:10.2514/3.2555 <https://doi.org/10.2514/3.2555>`__
.. [#shuster] M. D. Shuster and S. D. Oh, "Three-Axis Attitude Determination
   from Vector Observations," *Journal of Guidance and Control* 4(1):70–77,
   1981. `doi:10.2514/3.19717 <https://doi.org/10.2514/3.19717>`__
