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
radians, in the body frame) and the rate error
:math:`\delta\boldsymbol\omega`. After each correction, the
error is folded back into the quaternion,
:math:`\hat q \leftarrow \delta q(\delta\boldsymbol\theta) \otimes \hat q`,
and reset to zero. This keeps the quaternion normalized and avoids a 4×4
covariance for a quantity with only three degrees of freedom. Between samples
the filter assumes a constant body rate with white angular acceleration of
spectral density :math:`S_a` (the 3×3 ``acceleration_psd``), so the estimate
propagates as
:math:`\hat q_{k+1} = \delta q(-\hat{\boldsymbol\omega}\,\Delta t) \otimes \hat q_k`.

Linearized about the estimate, the error obeys

.. math::

   \delta\dot{\boldsymbol\theta} = -[\hat{\boldsymbol\omega}\times]\,\delta\boldsymbol\theta - \delta\boldsymbol\omega,
   \qquad
   \delta\dot{\boldsymbol\omega} = \text{white noise},

so over one step :math:`\Delta t` the covariance propagates as
:math:`P \leftarrow \Phi P \Phi^T + Q` with

.. math::

   \Phi = \begin{bmatrix} R(-\hat{\boldsymbol\omega}\Delta t) & -J_l(-\hat{\boldsymbol\omega}\Delta t)\,\Delta t \\ 0 & I \end{bmatrix},
   \qquad
   Q = \begin{bmatrix} \tfrac13\Delta t^3\, S_a & -\tfrac12\Delta t^2\, S_a \\ -\tfrac12\Delta t^2\, S_a & \Delta t\, S_a \end{bmatrix},

where :math:`R(\mathbf v)` is the attitude matrix of :math:`\delta q(\mathbf v)`
and :math:`J_l` is the left Jacobian of SO(3). A vector measurement
:math:`\mathbf b = A(q)\,\mathbf r`, such as the magnetic field or the Sun
direction in the body frame, has
:math:`H = \begin{bmatrix} -[(\hat A\mathbf r)\times] & 0 \end{bmatrix}`, and
the gyro has :math:`H = \begin{bmatrix} 0 & I \end{bmatrix}` (GenADCS
evaluates :math:`H` through each sensor's own measurement model, including
its mounting). Each update uses the Joseph form
:math:`P \leftarrow (I - KH)P(I - KH)^T + KRK^T`, and the reset multiplies the
attitude block by :math:`\Gamma = I + \tfrac12[\delta\boldsymbol\theta\times]`:
:math:`P \leftarrow \Gamma P \Gamma^T`.

This is not the classic MEKF of Lefferts, Markley and Shuster [#lefferts]_
(see also Markley and Crassidis, *Fundamentals of Spacecraft Attitude
Determination and Control*, 2014, ch. 6). There, the state is the attitude
error and the gyro bias, and the gyro is not a measurement: its reading,
minus the estimated bias, drives the propagation. GenADCS carries the rate as
a state and treats the gyro as one more sensor, so the filter also runs
without a gyro, and how the rate may change between samples is set by
``acceleration_psd``. Markley [#markley2003]_ compares the attitude error
representations used in these filters.

Because the rate is modeled as constant between samples,
``acceleration_psd`` must cover the real angular accelerations, including
commanded torques and the gyroscopic term
:math:`\boldsymbol\omega \times J\boldsymbol\omega`: roughly
:math:`S_a \approx a^2\,\Delta t\, I` for an angular acceleration :math:`a`. Here
the torque-free tumble has :math:`a \approx 1.2\times10^{-4}\ \text{rad/s}^2`,
so :math:`a^2\,\Delta t \approx 1.5\times10^{-7}\ \text{rad}^2/\text{s}^3`
with :math:`\Delta t = 10` s, close to the :math:`10^{-7}` used. For slews,
use an ``AugmentedAttitudeMEKF`` or ``AugmentedAttitudeUKF`` with a dynamics
block switched on (for example ``estimate_external_torque=True``): it then
predicts the rate with Euler's equations, using the inertia (``inertia=``,
by default the spacecraft's) and the actuator torque computed from the wheel
and magnetorquer commands.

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
the 4.7° average of single-sample TRIAD on the previous page. Like the TRIAD
figure, this is a noise-only lower bound: the filter is given exact reference
directions (see :doc:`attitude_determination`). The rate error averages
0.073 °/s, about the size of the gyro noise. That is a limit of the
constant-rate model: it has no prediction of how the rate changes, so the
rate estimate can only follow the noisy gyro readings.

The upper plot shows the angle between the estimated and simulated attitudes,
with the filter's 1-sigma uncertainty (the square root of the trace of its
3×3 attitude covariance). The lower plot shows the rate error. The simulated
attitude is used only to assess the estimator's error.

.. image:: ../_static/learning_adcs/attitude_estimation/extended_kalman_filter.png
   :alt: Top, MEKF attitude error between about 0.3 and 5 degrees over 1200 s, with the filter's 1-sigma line near 2 degrees. Bottom, rate error magnitude between about 0.0003 and 0.0025 rad/s.
   :width: 100%

The constructor arguments are documented in the class docstrings on the
:doc:`attitude estimator API page <../backends/hardware/estimator>`, which
also summarizes the other filters: ``AttitudeEKF``, which estimates the
quaternion directly with a 7×7 covariance, the unscented filters
``AttitudeSequentialUKF``, ``AttitudeBatchedUKF`` and
``AttitudeSequentialSRUKF``, and the augmented ``AugmentedAttitudeUKF`` and
``AugmentedAttitudeSRUKF``. Further reading is listed on the
:doc:`citations page <../contributing/citations>`.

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

.. [#lefferts] E. J. Lefferts, F. L. Markley and M. D. Shuster, "Kalman
   Filtering for Spacecraft Attitude Estimation," *Journal of Guidance,
   Control, and Dynamics* 5(5):417–429, 1982.
   `doi:10.2514/3.56190 <https://doi.org/10.2514/3.56190>`__
.. [#markley2003] F. L. Markley, "Attitude Error Representations for Kalman
   Filtering," *Journal of Guidance, Control, and Dynamics* 26(2):311–317,
   2003. `doi:10.2514/2.5048 <https://doi.org/10.2514/2.5048>`__
