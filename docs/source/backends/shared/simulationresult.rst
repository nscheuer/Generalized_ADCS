Simulation Result
=================

``GenADCS.backends.shared.simulationresult`` defines the common result schema
returned by ``simulate()`` across all backends, along with ``ResultsFormat`` to
select which fields are recorded.

Augmented attitude filter diagnostics
-------------------------------------

For an augmented MEKF, UKF or SRUKF, request the following fields with
``ResultsFormat``. Each recorded estimator tick reports its last successful
sensor correction. The MEKF processes direction sensors first, then gyros
and trackers. The unscented filters follow sensor order. A skipped reading
leaves the last accepted correction on that tick intact. With no accepted
correction the measurement fields remain NaN.

* ``measurement_innovation`` is the pre-fit error used for the update.
  ``measurement_innovation_covariance`` is its covariance.
* ``normalized_innovation_squared`` is the squared Mahalanobis distance
  in the active measurement coordinates. It describes one correction.
  For a fixed-bias magnetometer the three-axis score includes the radial
  component. A zero radial variance leaves that score undefined.
* ``measurement_residual`` is the post-fit error. The MEKF subtracts the
  linearized effect of the full state correction. The unscented filters
  evaluate the measurement model at the updated estimate.
* ``kalman_gain`` contains the six attitude-error and angular-rate rows.
  The update itself also uses the gain rows for the augmented states.

The innovation and residual have three slots each. Reshape covariance to
3 by 3 and gain to 6 by 3 in row-major order. Unused rows or columns are
NaN. A fine sensor uses two coordinates and a coarse Sun sensor uses one.
A star tracker uses three rotation coordinates even though the input is a
quaternion.

Result classes
--------------

.. autoclass:: GenADCS.backends.shared.simulationresult.SimulationResult
   :members:
   :undoc-members: false
   :show-inheritance:

.. autoclass:: GenADCS.backends.shared.simulationresult.SatelliteResult
   :members:
   :undoc-members: false
   :show-inheritance:

.. autoclass:: GenADCS.backends.shared.simulationresult.ResultsFormat
   :members:
   :undoc-members: false
   :show-inheritance:

.. autofunction:: GenADCS.backends.shared.simulationresult.record.record_samples
