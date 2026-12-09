Warm Start
==========

An MEKF must be given an initial state. Here we compute one from the first
sensor readings with **QUEST** (Shuster and Oh, 1981 [#shuster]_), written in
NumPy because GenADCS 0.3.0 has no initializer. QUEST uses the Sun and
magnetic field directions to solve for the initial attitude, and the first
gyro reading gives the initial angular rate. The gyro bias still starts at
zero and is estimated by the filter.

QUEST solves Wahba's problem [#wahba]_: find the attitude matrix :math:`A` that
minimizes

.. math::

   L(A) = \tfrac12 \sum_i a_i \,\lVert \mathbf b_i - A\,\mathbf r_i \rVert^2

for body directions :math:`\mathbf b_i`, reference directions
:math:`\mathbf r_i` and weights :math:`a_i`. Unlike TRIAD, it weighs every
direction by how much it is trusted (here by the inverse square of each
sensor's direction noise) instead of trusting the first one completely. The
optimal quaternion is the eigenvector of Davenport's 4×4 matrix :math:`K`
[#davenport]_ with the largest eigenvalue. QUEST finds that eigenvalue with
a few Newton steps on :math:`K`'s characteristic equation, starting from
:math:`\sum_i a_i`, and then gets the quaternion without a full eigenvalue
decomposition.

The two runs below use the same satellite, orbit, sensor noise, and true
initial state: the spacecraft starts 90° from the identity attitude. The cold
start assumes the identity attitude and zero rate, with a 0.5 rad attitude
uncertainty and a 0.003 rad/s rate uncertainty per axis, so its initial
errors are 3.1 sigma in attitude (90° against 0.5 rad) and about 5.8 sigma in
rate (0 against a true 0.0175 rad/s). The warm start uses the QUEST
attitude and the first gyro reading, with a 0.1 rad attitude uncertainty. The
first readings do not depend on the filter, so the script takes them from the
cold run.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_estimation/warm_start.py

      # save the figure
      python GenADCS/examples/learning_adcs/attitude_estimation/warm_start.py --save out

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_estimation/warm_start.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_estimation/warm_start.py
   :start-at: def quest(
   :end-before: def angle_error_deg

QUEST puts the initial attitude within 3.5° of the truth, against 90° for
the cold start. After its first update the warm-started filter is 3.1° off
and stays below 5° from then on. The cold-started filter's first update
brings it to 14.5°, and it does not stay below 5° until 80 s. After 300 s
both runs average 1.9° and follow almost the same curve, because they now see
the same measurements with similar uncertainty.

The attitude angle errors are overlaid so the initial difference and later
convergence can be compared directly.

.. image:: ../_static/learning_adcs/attitude_estimation/warm_start.png
   :alt: Attitude error over 600 s for a cold and a warm MEKF start. The cold start begins at about 14.5 degrees after its first update and needs about 80 s to fall below 5 degrees; the warm start begins near 3 degrees. After about 100 s the two curves nearly overlap.
   :width: 100%

Here the coarse Sun sensors and magnetometer are good enough that even the
cold start recovers within a few updates (on Python and Rust). With fewer sensors, larger initial
errors or a filter whose covariance is too small, a cold start can converge
slowly or not at all, which is why flight software usually warm-starts.
The warm start's initial covariance should describe QUEST's own error (here
0.1 rad against an actual 3.5°). This script also lets the filter's first
update use the same readings QUEST used, so that sample is counted twice; a
flight implementation would start the filter at the next sample.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - Pass the warm-start values as the filter's first three arguments:
     ``AugmentedAttitudeMEKF(q_quest, w_gyro, covariance, ...)``. The
     quaternion is scalar first and maps inertial vectors into the body frame.
   - The first gyro reading still contains the gyro bias. Keep the initial
     rate and bias uncertainties large enough for the filter to separate
     them.
   - Further reading is listed on the
     :doc:`citations page <../contributing/citations>`.

.. [#shuster] M. D. Shuster and S. D. Oh, "Three-Axis Attitude Determination
   from Vector Observations," *Journal of Guidance and Control* 4(1):70–77,
   1981. `doi:10.2514/3.19717 <https://doi.org/10.2514/3.19717>`__
.. [#wahba] G. Wahba, "A Least Squares Estimate of Satellite Attitude,"
   *SIAM Review* 7(3):409, 1965.
   `doi:10.1137/1007077 <https://doi.org/10.1137/1007077>`__
.. [#davenport] P. B. Davenport, "A Vector Approach to the Algebra of
   Rotations with Applications," NASA TN D-4696, 1968.
   `NTRS 19680021122 <https://ntrs.nasa.gov/citations/19680021122>`__
