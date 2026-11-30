Extended Kalman Filter
======================

TRIAD determines attitude from two direction measurements at one instant.
A filter also propagates its estimate between measurements and corrects it
as new readings arrive. This example uses a multiplicative extended Kalman
filter (MEKF) with the same noisy Sun sensors, magnetometer, and biased gyros
as the previous pages. Throughout this unit, "EKF" means this multiplicative
EKF: GenADCS's ``AttitudeMEKF`` and, on the next pages,
``AugmentedAttitudeMEKF`` (see the
:doc:`attitude estimator API page <../backends/hardware/estimator>`).

The MEKF keeps a unit quaternion :math:`\hat q` and a body rate
:math:`\hat{\boldsymbol\omega}` as its estimate, but its covariance describes
a small three-component attitude error :math:`\delta\boldsymbol\theta` (in
radians, in the body frame) and the rate error. After each correction, the
error is folded back into the quaternion,
:math:`\hat q \leftarrow \delta q(\delta\boldsymbol\theta) \otimes \hat q`,
and reset to zero. This keeps the quaternion normalized and avoids a 4×4
covariance for a quantity with only three degrees of freedom. Between samples
the filter assumes a constant body rate with white angular acceleration, set
by ``acceleration_psd``.

``AttitudeMEKF`` has no bias state. It subtracts each gyro's configured
``bias`` as a known calibration, so on this page the gyro bias is treated as
known. The next page makes the bias unknown and estimates it.

The filter starts 20° away from the true attitude, with the true rate. Its
initial covariance is :math:`(0.2\ \text{rad})^2` on each attitude axis and
:math:`(0.003\ \text{rad/s})^2` on each rate axis.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_estimation/extended_kalman_filter.py

      # save the figure
      python GenADCS/examples/learning_adcs/attitude_estimation/extended_kalman_filter.py --save out

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

The sensors are the same as on :doc:`why_filter`. The estimator goes into the
``ADCSSubsystem`` with them:

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_estimation/extended_kalman_filter.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_estimation/extended_kalman_filter.py
   :start-at: # The filter: initial attitude
   :end-before: run = result.satellites

The estimator runs on the first readings at :math:`t = 0`, so the first
recorded estimate is already corrected: the 20° initial error drops to 3.4°
in one update, and the filter's own 1-sigma attitude uncertainty falls to
5.0°. After 600 s the attitude error averages 1.7° (at most 3.9°), well below
the 4.7° average of single-sample TRIAD on the previous page. The rate error
averages 0.073 °/s, about the size of the gyro noise.

The upper plot shows the angle between the estimated and simulated attitudes,
with the filter's 1-sigma uncertainty (the square root of the trace of its
3×3 attitude covariance). The lower plot shows the rate error. The simulated
attitude is used only to assess the estimator's error.

.. image:: ../_static/learning_adcs/attitude_estimation/extended_kalman_filter.png
   :alt: Top, MEKF attitude error between about 0.3 and 5 degrees over 1200 s, with the filter's 1-sigma line near 2 degrees. Bottom, rate error magnitude between about 0.0003 and 0.0025 rad/s.
   :width: 100%

For the full derivations and every constructor argument, see the
:doc:`attitude estimator API page <../backends/hardware/estimator>`. It also
covers the other filters: ``AttitudeEKF``, which estimates the quaternion
directly with a 7×7 covariance, the unscented filters
``AttitudeSequentialUKF``, ``AttitudeBatchedUKF`` and
``AttitudeSequentialSRUKF``, and the augmented ``AugmentedAttitudeUKF`` and
``AugmentedAttitudeSRUKF``.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - Record the estimate and the filter's uncertainty with
     ``ResultsFormat(estimated_attitude=True, estimated_rate=True, estimated_attitude_covariance=True)``.
     The attitude covariance is stored flattened, 9 values per sample.
   - ``AbsoluteKnowledgeErrorQuaternionPlot`` and
     ``AbsoluteKnowledgeErrorRatePlot`` compare the estimate with the truth;
     ``option="magnitude"`` gives one line instead of three components.
   - The estimator runs every ``ADCSSubsystem.N`` steps. Pass the same ``N``
     to ``ResultsFormat`` so that every recorded sample is an estimator
     sample.
