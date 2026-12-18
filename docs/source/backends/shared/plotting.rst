Plotting
========

``GenADCS.backends.shared.plotting`` provides :func:`plot` and composable
:class:`Subplot` classes for visualizing ``SimulationResult`` objects.

Estimator diagnostic plots use the measured components at each tick.
For example, a two-angle innovation of (3, 4) has magnitude 5 even
when the third channel contains NaN padding. Missing readings leave
gaps, and isolated samples appear as dots. Innovation and residual
units depend on the sensor.

.. autofunction:: GenADCS.backends.shared.plotting.plot

.. autoclass:: GenADCS.backends.shared.plotting.Subplot
   :members:
   :undoc-members: false
   :show-inheritance:

Built-in Subplots
-----------------

.. toctree::
   :maxdepth: 1

   plots/AttitudePlot
   plots/RatePlot
   plots/PositionPlot
   plots/VelocityPlot
   plots/WheelMomentumPlot
   plots/WheelSpeedPlot
   plots/SatelliteAttitudeQuaternionPlot
   plots/SatelliteAttitudeQXPlot
   plots/SatelliteAttitudeQYPlot
   plots/SatelliteAttitudeQZPlot
   plots/SatelliteAttitudeQWPlot
   plots/EulerAnglePlot
   plots/MRPPlot
   plots/RodriguezPlot
   plots/BodyAngularRatePlot
   plots/InertialAngularRatePlot
   plots/AngularMagnitudePlot
   plots/AltitudePlot
   plots/LatLonPlot
   plots/SunVectorPlot
   plots/EclipseStatePlot
   plots/EarthVectorPlot
   plots/AtmosphericDensityPlot
   plots/RelativeAtmosphericVelocityPlot
   plots/MagneticFieldPlot
   plots/MagneticFieldMagnitudePlot
   plots/AerodynamicForcePlot
   plots/AerodynamicTorquePlot
   plots/SRPForcePlot
   plots/SRPTorquePlot
   plots/LunisolarForcePlot
   plots/GravityGradientTorquePlot
   plots/JForcePlot
   plots/MagneticTorquePlot
   plots/GyroscopePlot
   plots/MagnetometerPlot
   plots/StarTrackerPlot
   plots/CoarseSunSensorPlot
   plots/FineSunSensorPlot
   plots/FineEarthSensorPlot
   plots/GNSSPositionPlot
   plots/GNSSVelocityPlot
   plots/AccelerometerPlot
   plots/ForcePlot
   plots/TorquePlot
   plots/EstimatedAttitudePlot
   plots/EstimatedRatePlot
   plots/EstimatedAttitudeCovariancePlot
   plots/EstimatedRateCovariancePlot
   plots/EstimatedBiasPlot
   plots/EstimatedInertiaPlot
   plots/EstimatedResidualDipolePlot
   plots/EstimatedExternalTorquePlot
   plots/AbsoluteKnowledgeErrorQuaternionPlot
   plots/AbsoluteKnowledgeErrorRatePlot
   plots/AbsolutePointingErrorPlot
   plots/AttitudeControlErrorPlot
   plots/MeasurementInnovationPlot
   plots/MeasurementInnovationCovariancePlot
   plots/NormalizedInnovationSquaredPlot
   plots/NormalizedEstimationErrorSquaredPlot
   plots/MeasurementResidualPlot
   plots/KalmanGainPlot
   plots/GoalAttitudePlot
   plots/GoalRatePlot
   plots/FeedforwardTorquePlot
   plots/FeedforwardAttitudePlot
   plots/FeedforwardRatePlot
   plots/ReferenceTorquePlot
   plots/CommandedWheelTorquePlot
   plots/CommandedMagneticDipolePlot
   plots/OBCModePlot
   plots/ADCSModePlot
