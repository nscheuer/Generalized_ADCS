Citations
=========

This page tracks the source literature behind GenADCS's algorithms,
environmental models and reusable technical methods. Each entry links to the
relevant documentation, gives the original citation, and links to the source.

When adding a new paper-derived algorithm or model, include the documentation
page where it is described and cite the source used for its equations,
assumptions or parameter values.

Project information and the usage disclaimer are on the
:doc:`About page <about>`.

Control laws
------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 45 15

   * - Model
     - Documentation
     - Original citation
     - Paper
   * - Lovera-Astolfi magnetic PD control
     - :doc:`Lovera <../backends/hardware/controllers/lovera>`
     - M\. Lovera and A. Astolfi, "Global Magnetic Attitude Control of Inertially Pointing Spacecraft," *Journal of Guidance, Control, and Dynamics*, Vol. 28, No. 5, 2005, pp. 1065-1072. See also M. Lovera and A. Astolfi, "Spacecraft Attitude Control Using Magnetic Actuators," *Automatica*, Vol. 40, No. 8, 2004, pp. 1405-1414.
     - `doi:10.2514/1.11844 <https://doi.org/10.2514/1.11844>`__; `doi:10.1016/j.automatica.2004.02.022 <https://doi.org/10.1016/j.automatica.2004.02.022>`__
   * - Wisniewski constant-gain magnetic control
     - :doc:`Wisniewski <../backends/hardware/controllers/wisniewski>`
     - GenADCS's constant-gain variant, the unit-field law :math:`\mathbf{m} = \hat{\mathbf{B}} \times (-K_p \mathbf{e} - K_d \boldsymbol{\omega}_e)`. Related work on fully magnetic attitude control: R. Wisniewski and M. Blanke, "Fully Magnetic Attitude Control for Spacecraft Subject to Gravity Gradient," *Automatica*, Vol. 35, No. 7, 1999, pp. 1201-1214. The 0.2.x sliding-mode version followed R. Wisniewski, "Sliding Mode Attitude Control for Magnetic Actuated Satellite," *IFAC Proceedings Volumes*, Vol. 31, No. 21, 1998, pp. 179-184.
     - `doi:10.1016/S0005-1098(99)00021-7 <https://doi.org/10.1016/S0005-1098(99)00021-7>`__; `doi:10.1016/S1474-6670(17)41076-7 <https://doi.org/10.1016/S1474-6670(17)41076-7>`__
   * - Hogan-Schaub continuous momentum dumping
     - :doc:`HoganSchaubManagement <../backends/hardware/controllers/desaturation/hogan_schaub_desaturation>`
     - E\. A. Hogan and H. Schaub, "Three-Axis Attitude Control Using Redundant Reaction Wheels with Continuous Momentum Dumping," *Journal of Guidance, Control, and Dynamics*, Vol. 38, No. 10, 2015, pp. 1865-1871.
     - `doi:10.2514/1.G000812 <https://doi.org/10.2514/1.G000812>`__
   * - Magnetorquer momentum unloading (cross-product law)
     - :doc:`HoganSchaubManagement <../backends/hardware/controllers/desaturation/hogan_schaub_desaturation>`
     - P\. J. Camillo and F. L. Markley, "Orbit-Averaged Behavior of Magnetic Control Laws for Momentum Unloading," *Journal of Guidance and Control*, Vol. 3, No. 6, 1980, pp. 563-568.
     - `doi:10.2514/3.19725 <https://doi.org/10.2514/3.19725>`__
   * - B-dot magnetic detumbling
     - :doc:`BDot <../backends/hardware/controllers/bdot>`
     - A\. C. Stickler and K. T. Alfriend, "Elementary Magnetic Attitude Control System," *Journal of Spacecraft and Rockets*, Vol. 13, No. 5, 1976, pp. 282-287.
     - `doi:10.2514/3.57089 <https://doi.org/10.2514/3.57089>`__
   * - B-cross magnetic detumbling
     - :doc:`BCross <../backends/hardware/controllers/bcross>`
     - Analysis of the B-cross law: G. Avanzini and F. Giulietti, "Magnetic Detumbling of a Rigid Spacecraft," *Journal of Guidance, Control, and Dynamics*, Vol. 35, No. 4, 2012, pp. 1326-1334.
     - `doi:10.2514/1.53074 <https://doi.org/10.2514/1.53074>`__
   * - Magnetorquer-only spin-stabilized vector pointing (MagSpin)
     - :doc:`MagSpin <../backends/hardware/controllers/magspin>`
     - Algorithm 1 of P. Fisch, P. Cachim, M. Holliday, R. Ventura, P. Lourenço and Z. Manchester, "A Lyapunov-Based Magnetorquer-Only Sun-Pointing Controller," IEEE Aerospace Conference, Big Sky, MT, 2026.
     - (conference paper)

Sensor models
-------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 45 15

   * - Model
     - Class
     - Original citation
     - Paper
   * - Cosine-law coarse Sun sensors, single and as an opposed pair
     - ``CoarseSunSensor``, ``CoarseSunSensorPair``
     - F\. L. Markley and J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination and Control*, Springer, New York, 2014, Ch. 4, "Sensors and Actuators." The pair is GenADCS 0.2.2's ``SunPair``.
     - `doi:10.1007/978-1-4939-0802-8 <https://doi.org/10.1007/978-1-4939-0802-8>`__

Satellite factory presets
-------------------------

Mission and part sources for the presets in :doc:`../satellite_factory`. Each
preset's docstring and table row names the values it takes from its source.

.. list-table::
   :header-rows: 1
   :widths: 20 20 45 15

   * - Data
     - Factory
     - Original citation
     - Paper
   * - ESTCube-1 inertia, HMC5883L, ITG-3200 and S3931 error models
     - ``create_estcube1_cubesat`` and its parts
     - A\. Slavinskis, H. Ehrpais, H. Kuuste, I. Sünter et al., "Flight Results of ESTCube-1 Attitude Determination System," *Journal of Aerospace Engineering*, Vol. 29, No. 1, 2016.
     - `doi:10.1061/(ASCE)AS.1943-5525.0000504 <https://doi.org/10.1061/(ASCE)AS.1943-5525.0000504>`__
   * - ESTCube-1 coil dipole
     - ``create_estcube1_magnetorquers``
     - H\. Ehrpais, J. Kütt, I. Sünter et al., "Nanosatellite spin-up using magnetic actuators: ESTCube-1 flight results," *Acta Astronautica*, Vol. 128, 2016, pp. 210-216.
     - `doi:10.1016/j.actaastro.2016.07.032 <https://doi.org/10.1016/j.actaastro.2016.07.032>`__
   * - MOVE-II inertia
     - ``create_moveii_cubesat``
     - J\. Kiesbye, D. Messmann, M. Preisinger, G. Reina et al., "Hardware-In-The-Loop and Software-In-The-Loop Testing of the MOVE-II CubeSat," *Aerospace*, Vol. 6, No. 12, 2019, 130.
     - `doi:10.3390/aerospace6120130 <https://doi.org/10.3390/aerospace6120130>`__
   * - MOVE-II PCB coil dipole and residual dipole
     - ``create_moveii_pcb_magnetorquers``
     - D\. Messmann, F. Coelho, P. Niermeyer, M. Langer, H. Huang and U. Walter, "Magnetic Attitude Control for the MOVE-II Mission," *7th European Conference for Aeronautics and Aerospace Sciences (EUCASS)*, 2017.
     - `doi:10.13009/EUCASS2017-664 <https://doi.org/10.13009/EUCASS2017-664>`__
   * - BMX055 and NANO-ISS60 error models
     - ``create_bmx055_magnetometers``, ``create_bmx055_gyros``, ``create_nano_iss60_sun_sensors``
     - J\. Kiesbye, "Hardware-in-the-Loop Verification of the Distributed, Magnetorquer-Based Attitude Determination & Control System of the CubeSat MOVE-II," Master's thesis RT-MA 2017/16, Technical University of Munich, 2017.
     - `mediaTUM <https://mediatum.ub.tum.de/doc/1483411/document.pdf>`__
   * - RAX inertia and layout
     - ``create_rax1_cubesat``
     - J\. C. Springmann, A. J. Sloboda, A. T. Klesh, M. W. Bennett and J. W. Cutler, "The attitude determination system of the RAX satellite," *Acta Astronautica*, Vol. 75, 2012, pp. 120-135.
     - `doi:10.1016/j.actaastro.2012.02.001 <https://doi.org/10.1016/j.actaastro.2012.02.001>`__
   * - RAX-2 flight results
     - ``create_rax2_cubesat``
     - J\. C. Springmann and J. W. Cutler, "Flight results of a low-cost attitude determination system," *Acta Astronautica*, Vol. 99, 2014, pp. 201-214.
     - `doi:10.1016/j.actaastro.2014.02.026 <https://doi.org/10.1016/j.actaastro.2014.02.026>`__
   * - SFH2430 photodiode gain and noise
     - ``create_osram_sfh2430_sun_sensors``
     - J\. C. Springmann and J. W. Cutler, "On-Orbit Calibration of Photodiodes for Attitude Determination," *Journal of Guidance, Control, and Dynamics*, Vol. 37, No. 6, 2014, pp. 1808-1823.
     - `doi:10.2514/1.G000175 <https://doi.org/10.2514/1.G000175>`__
   * - ADIS16405 and MicroMag3 error models
     - ``create_adis16405_gyros``, ``create_adis16405_magnetometers``, ``create_micromag3_magnetometers``
     - J\. C. Springmann, *Satellite Attitude Determination with Low-Cost Sensors*, Ph.D. dissertation, University of Michigan, 2013.
     - `hdl:2027.42/102312 <https://hdl.handle.net/2027.42/102312>`__
   * - LightSail 2 inertia, COM, wheel, magnetometers, gyros
     - ``create_lightsail2`` and its parts
     - J\. R. Mansell, J. M. Bellardo, B. Betts, B. Plante et al., "LightSail 2 Solar Sail Control and Orbit Evolution," *Aerospace*, Vol. 10, No. 7, 2023, 579.
     - `doi:10.3390/aerospace10070579 <https://doi.org/10.3390/aerospace10070579>`__
   * - LightSail 2 torque rods and sail
     - ``create_stras_space_torque_rods``, ``create_lightsail2``
     - D\. A. Spencer, B. Betts, J. M. Bellardo et al., "The LightSail 2 solar sailing technology demonstration," *Advances in Space Research*, Vol. 67, No. 9, 2021, pp. 2878-2889.
     - `doi:10.1016/j.asr.2020.06.029 <https://doi.org/10.1016/j.asr.2020.06.029>`__

Environment models
------------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 45 15

   * - Model
     - Class
     - Original citation
     - Reference
   * - Planetary and lunar ephemeris
     - ``DE421``
     - W\. M. Folkner, J. G. Williams, and D. H. Boggs, "The Planetary and Lunar Ephemeris DE 421," *IPN Progress Report* 42-178 (2009). GenADCS reads the JPL kernel with its own Numba code.
     - `IPN Progress Report 42-178 <https://ipnpr.jpl.nasa.gov/progress_report/42-178/178C.pdf>`__
   * - IGRF geomagnetic field
     - ``IGRF14``
     - International Association of Geomagnetism and Aeronomy, *IGRF-14* (2024), coefficient dataset. Also cite C. Beggan et al., "International geomagnetic reference field: the fourteenth generation," *Earth, Planets and Space*, 78, 127 (2026).
     - `IGRF-14 coefficient dataset, doi:10.5281/zenodo.14012302 <https://doi.org/10.5281/zenodo.14012302>`__; `IGRF-14 paper, doi:10.1186/s40623-025-02360-0 <https://doi.org/10.1186/s40623-025-02360-0>`__
   * - World Magnetic Model
     - ``WMM``
     - U.S. National Oceanic and Atmospheric Administration (NOAA), National Centers for Environmental Information (NCEI), *World Magnetic Model 2025*; developed with the British Geological Survey (BGS).
     - `NOAA WMM 2025 <https://www.ncei.noaa.gov/products/world-magnetic-model>`__
   * - CHAOS-8.7 internal geomagnetic field
     - ``CHAOS8``
     - C\. Kloss, C. C. Finlay, N. Olsen, L. Tøffner-Clausen, N. Gillet and A. Grayver, "The CHAOS-8 geomagnetic field model," *Earth, Planets and Space*, 78, 21 (2026). Coefficient data: CHAOS-8.7 (CC BY 4.0).
     - `CHAOS-8 paper, doi:10.1186/s40623-025-02352-0 <https://doi.org/10.1186/s40623-025-02352-0>`__; `CHAOS-8.7 data, doi:10.5281/zenodo.22959079 <https://doi.org/10.5281/zenodo.22959079>`__
   * - NRLMSISE-00 neutral atmosphere
     - ``NRLMSISE00``
     - J\. M. Picone, A. E. Hedin, D. P. Drob, and A. C. Aikin, "NRLMSISE-00 empirical model of the atmosphere: Statistical comparisons and scientific issues," *J. Geophys. Res.*, 107(A12), 1468 (2002). Developed at the U.S. Naval Research Laboratory (NRL).
     - `doi:10.1029/2002JA009430 <https://doi.org/10.1029/2002JA009430>`__

Single-frame attitude determination
-----------------------------------

GenADCS's estimators are recursive filters. These single-frame methods are
derived and implemented in the Learning ADCS lessons.

.. list-table::
   :header-rows: 1
   :widths: 25 60 15

   * - Method
     - Original citation
     - Paper
   * - Wahba's problem (the loss every single-frame method minimizes)
     - G\. Wahba, "A Least Squares Estimate of Satellite Attitude," *SIAM Review*, Vol. 7, No. 3, 1965, p. 409.
     - `doi:10.1137/1007077 <https://doi.org/10.1137/1007077>`__
   * - TRIAD two-vector attitude determination
     - H\. D. Black, "A Passive System for Determining the Attitude of a Satellite," *AIAA Journal*, Vol. 2, No. 7, 1964, pp. 1350-1351.
     - `doi:10.2514/3.2555 <https://doi.org/10.2514/3.2555>`__
   * - Davenport's q-method
     - P\. B. Davenport, "A Vector Approach to the Algebra of Rotations with Applications," NASA TN D-4696, 1968.
     - `NTRS 19680021122 <https://ntrs.nasa.gov/citations/19680021122>`__
   * - QUEST and the optimal attitude covariance
     - M\. D. Shuster and S. D. Oh, "Three-Axis Attitude Determination from Vector Observations," *Journal of Guidance and Control*, Vol. 4, No. 1, 1981, pp. 70-77.
     - `doi:10.2514/3.19717 <https://doi.org/10.2514/3.19717>`__
   * - Survey of single-frame attitude estimators
     - F\. L. Markley and D. Mortari, "Quaternion Attitude Estimation Using Vector Observations," *Journal of the Astronautical Sciences*, Vol. 48, No. 2-3, 2000, pp. 359-380.
     - (journal article)

Recursive estimators
--------------------

The estimator classes are described in :doc:`../backends/hardware/estimator`.

.. list-table::
   :header-rows: 1
   :widths: 20 20 45 15

   * - Method
     - Class
     - Original citation
     - Paper
   * - Multiplicative extended Kalman filter (MEKF)
     - ``AttitudeMEKF``, ``AugmentedAttitudeMEKF``
     - E\. J. Lefferts, F. L. Markley and M. D. Shuster, "Kalman Filtering for Spacecraft Attitude Estimation," *Journal of Guidance, Control, and Dynamics*, Vol. 5, No. 5, 1982, pp. 417-429. GenADCS's MEKF differs from this formulation: it keeps the body rate as a state and treats the gyro as a measurement, instead of driving the propagation with the gyro and estimating its bias.
     - `doi:10.2514/3.56190 <https://doi.org/10.2514/3.56190>`__
   * - Attitude error representations (multiplicative error state)
     - ``AttitudeMEKF``, ``AugmentedAttitudeMEKF``
     - F\. L. Markley, "Attitude Error Representations for Kalman Filtering," *Journal of Guidance, Control, and Dynamics*, Vol. 26, No. 2, 2003, pp. 311-317.
     - `doi:10.2514/2.5048 <https://doi.org/10.2514/2.5048>`__
   * - Residual dipole estimation
     - ``AugmentedAttitudeMEKF``
     - Related work on estimating and compensating the residual magnetic dipole: T. Inamori, N. Sako and S. Nakasuka, "Magnetic Dipole Moment Estimation and Compensation for an Accurate Attitude Control in Nano-Satellite Missions," *Acta Astronautica*, Vol. 68, No. 11-12, 2011, pp. 2038-2046.
     - `doi:10.1016/j.actaastro.2010.10.022 <https://doi.org/10.1016/j.actaastro.2010.10.022>`__
   * - Unscented transform and unscented Kalman filter
     - ``AttitudeSequentialUKF``, ``AttitudeBatchedUKF``, ``AugmentedAttitudeUKF``
     - S\. J. Julier and J. K. Uhlmann, "Unscented Filtering and Nonlinear Estimation," *Proceedings of the IEEE*, Vol. 92, No. 3, 2004, pp. 401-422. E. A. Wan and R. van der Merwe, "The Unscented Kalman Filter for Nonlinear Estimation," *IEEE Adaptive Systems for Signal Processing, Communications, and Control Symposium*, 2000, pp. 153-158.
     - `doi:10.1109/JPROC.2003.823141 <https://doi.org/10.1109/JPROC.2003.823141>`__; `doi:10.1109/ASSPCC.2000.882463 <https://doi.org/10.1109/ASSPCC.2000.882463>`__
   * - Square-root unscented Kalman filter
     - ``AttitudeSequentialSRUKF``, ``AugmentedAttitudeSRUKF``
     - R\. van der Merwe and E. A. Wan, "The Square-Root Unscented Kalman Filter for State and Parameter-Estimation," *IEEE International Conference on Acoustics, Speech, and Signal Processing (ICASSP)*, 2001, pp. 3461-3464.
     - `doi:10.1109/ICASSP.2001.940586 <https://doi.org/10.1109/ICASSP.2001.940586>`__
   * - Unscented filtering for spacecraft attitude
     - All UKF and SRUKF classes
     - J\. L. Crassidis and F. L. Markley, "Unscented Filtering for Spacecraft Attitude Estimation," *Journal of Guidance, Control, and Dynamics*, Vol. 26, No. 4, 2003, pp. 536-542.
     - `doi:10.2514/2.5102 <https://doi.org/10.2514/2.5102>`__
   * - Censored (clipped) coarse Sun sensor update
     - ``AttitudeEKF``, ``AttitudeMEKF``, ``AttitudeSequentialUKF``, ``AttitudeSequentialSRUKF``, ``AttitudeBatchedUKF``
     - B\. Allik, C. Miller, M. J. Piovoso and R. Zurakowski, "The Tobit Kalman Filter: An Estimator for Censored Measurements," *IEEE Transactions on Control Systems Technology*, Vol. 24, No. 1, 2016, pp. 365-371. GenADCS clips the noise-free reading and adds the noise afterwards, as its sensor does, and bounds the step for wide priors; see the estimator page.
     - `doi:10.1109/TCST.2015.2432155 <https://doi.org/10.1109/TCST.2015.2432155>`__
   * - No-reading (non-detection) update of the fine Sun and fine Earth sensors
     - ``AttitudeSequentialUKF``, ``AttitudeSequentialSRUKF`` (``fine_sensor_no_reading_update``)
     - B\. Allik, C. Miller, M. J. Piovoso and R. Zurakowski, "The Tobit Kalman Filter: An Estimator for Censored Measurements," *IEEE Transactions on Control Systems Technology*, Vol. 24, No. 1, 2016, pp. 365-371. GenADCS uses the fully censored case (no reading at all): the moments of the truncated normal distribution, applied to the angle from the edge of the field of view, with the spread widened when the silence was unexpected; see the estimator page.
     - `doi:10.1109/TCST.2015.2432155 <https://doi.org/10.1109/TCST.2015.2432155>`__
   * - Second-order measurement underweighting (``fine_sensor_underweighting``)
     - ``AttitudeSequentialUKF``, ``AttitudeSequentialSRUKF``
     - R\. Zanetti, K. J. DeMars, and R. H. Bishop, "Underweighting Nonlinear Measurements," *Journal of Guidance, Control, and Dynamics*, Vol. 33, No. 5, 2010, pp. 1670-1675. GenADCS adds only the part of the second-order covariance that the sigma points do not already contain.
     - `doi:10.2514/1.50596 <https://doi.org/10.2514/1.50596>`__

``AttitudeEKF`` is a standard extended Kalman filter on the full quaternion
and body-rate state, with no single source.
