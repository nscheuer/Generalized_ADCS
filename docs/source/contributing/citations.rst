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
     - Algorithm 1 of P. Fisch, P. Cachim, M. Holliday, R. Ventura, P. Lourenço and Z. Manchester, "A Lyapunov-Based Magnetorquer-Only Sun-Pointing Controller," *2026 IEEE Aerospace Conference*, Big Sky, MT, 2026, pp. 1-15.
     - `doi:10.1109/AERO66936.2026.11519962 <https://doi.org/10.1109/AERO66936.2026.11519962>`__
   * - MRP feedback linearization
     - :doc:`MRPFeedbackLinearized <../backends/hardware/controllers/feedback/mrp_feedback_linearization>`
     - GenADCS's feedback-linearized tracking law on the modified Rodrigues parameter (MRP) error, :math:`\ddot{\mathbf{e}} + K_D \dot{\mathbf{e}} + K_P \mathbf{e} = 0`, with no single source. MRP kinematics, the shadow set and attitude feedback control are treated in H. Schaub and J. L. Junkins, *Analytical Mechanics of Space Systems*, 4th ed., AIAA, 2018.
     - `doi:10.2514/4.105210 <https://doi.org/10.2514/4.105210>`__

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
     - NOAA NCEI Geomagnetic Modeling Team; British Geological Survey. 2024: *World Magnetic Model 2025*. NOAA National Centers for Environmental Information. (NOAA is the U.S. National Oceanic and Atmospheric Administration; NCEI is its National Centers for Environmental Information.)
     - `doi:10.25921/aqfd-sd83 <https://doi.org/10.25921/aqfd-sd83>`__; `NOAA WMM 2025 <https://www.ncei.noaa.gov/products/world-magnetic-model>`__
   * - CHAOS-8.7 internal geomagnetic field
     - ``CHAOS8``
     - C\. Kloss, C. C. Finlay, N. Olsen, L. Tøffner-Clausen, N. Gillet and A. Grayver, "The CHAOS-8 geomagnetic field model," *Earth, Planets and Space*, 78, 21 (2026). Coefficient data: CHAOS-8.7 (CC BY 4.0).
     - `CHAOS-8 paper, doi:10.1186/s40623-025-02352-0 <https://doi.org/10.1186/s40623-025-02352-0>`__; `CHAOS-8.7 data, doi:10.5281/zenodo.22959079 <https://doi.org/10.5281/zenodo.22959079>`__
   * - NRLMSISE-00 neutral atmosphere
     - ``NRLMSISE00``
     - J\. M. Picone, A. E. Hedin, D. P. Drob, and A. C. Aikin, "NRLMSISE-00 empirical model of the atmosphere: Statistical comparisons and scientific issues," *J. Geophys. Res.*, 107(A12), 1468 (2002). Developed at the U.S. Naval Research Laboratory (NRL). Implementations: the C++ backend compiles D. Brodowski's C translation of the NRL Fortran code (NRLMSISE-00 C source code package, release 20041227); the Python backend is adapted from the Python transcription of that C code in N. Donatelli's port of the NRL Tracker Component Library; the Rust backend uses the ``nrlmsise00`` crate.
     - `doi:10.1029/2002JA009430 <https://doi.org/10.1029/2002JA009430>`__; `C package <https://git.linta.de/~brodo/nrlmsise-00.git>`__; `Python port <https://github.com/nedonatelli/TCL>`__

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
     - `doi:10.1007/BF03546284 <https://doi.org/10.1007/BF03546284>`__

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

Numerical methods, frames and constants
---------------------------------------

Sources for the numerical methods, frame models and physical constants shared
by the three backends. Where a value in the code differs from the source, or
has no recorded source, the entry says so.

.. list-table::
   :header-rows: 1
   :widths: 20 20 45 15

   * - Method or constant
     - Code
     - Original citation
     - Reference
   * - Philox4x32-10 counter-based random numbers
     - ``helpers/random/philox``
     - J\. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw, "Parallel Random Numbers: As Easy as 1, 2, 3," *Proceedings of the 2011 International Conference for High Performance Computing, Networking, Storage and Analysis (SC '11)*, 2011, pp. 1-12.
     - `doi:10.1145/2063384.2063405 <https://doi.org/10.1145/2063384.2063405>`__
   * - DOP853 adaptive Runge-Kutta integrator
     - ``CoupledDOP853Propagator``
     - E\. Hairer, S. P. Nørsett and G. Wanner, *Solving Ordinary Differential Equations I: Nonstiff Problems*, 2nd rev. ed., Springer Series in Computational Mathematics, Springer, 1993. The coefficient tables are taken from SciPy (``scipy.integrate._ivp.dop853_coefficients``).
     - `doi:10.1007/978-3-540-78862-1 <https://doi.org/10.1007/978-3-540-78862-1>`__; `SciPy coefficients <https://github.com/scipy/scipy/blob/main/scipy/integrate/_ivp/dop853_coefficients.py>`__
   * - Precession, nutation and sidereal time (rotations between GCRF, TEME and ECEF)
     - ``helpers/math/frames``
     - IAU 1976 precession: J. H. Lieske, T. Lederle, W. Fricke and B. Morando, "Expressions for the Precession Quantities Based upon the IAU (1976) System of Astronomical Constants," *Astronomy and Astrophysics*, Vol. 58, No. 1-2, 1977, pp. 1-16. Nutation: P. K. Seidelmann, "1980 IAU Theory of Nutation: The Final Report of the IAU Working Group on Nutation," *Celestial Mechanics*, Vol. 27, No. 1, 1982, pp. 79-106; GenADCS keeps the four largest terms, rounded to 0.01 arcsecond. Greenwich mean sidereal time (GMST82): S. Aoki, B. Guinot, G. H. Kaplan, H. Kinoshita, D. D. McCarthy and P. K. Seidelmann, "The New Definition of Universal Time," *Astronomy and Astrophysics*, Vol. 105, No. 2, 1982, pp. 359-361.
     - `Nutation, doi:10.1007/BF01228952 <https://doi.org/10.1007/BF01228952>`__
   * - WGS 84 ellipsoid; Earth's gravitational parameter and reference radius
     - ``ecef_to_geodetic``, ``Earth``, ``JGravityModel``
     - National Imagery and Mapping Agency, *Department of Defense World Geodetic System 1984: Its Definition and Relationships with Local Geodetic Systems*, NIMA TR8350.2, 3rd ed., 4 July 1997, with Amendment 1 of 3 January 2000: semi-major axis 6 378 137.0 m, first eccentricity squared 6.69437999014e-3, GM = 3.986004418e14 m\ :sup:`3`/s\ :sup:`2`. The same GM is in Table 1.1 of the *IERS Conventions (2010)*, IERS Technical Note No. 36.
     - `NIMA TR8350.2 (archived copy) <https://web.archive.org/web/20210301161832/https://earth-info.nga.mil/GandG/publications/tr8350.2/wgs84fin.pdf>`__; `IERS Conventions (2010), chapter 1 <https://iers-conventions.obspm.fr/content/chapter1/icc1.pdf>`__
   * - Earth zonal harmonics J2 to J6
     - ``JGravityModel``
     - EGM96: F. G. Lemoine, S. C. Kenyon, J. K. Factor et al., *The Development of the Joint NASA GSFC and the National Imagery and Mapping Agency (NIMA) Geopotential Model EGM96*, NASA/TP-1998-206861, 1998. EGM2008: N. K. Pavlis, S. A. Holmes, S. C. Kenyon and J. K. Factor, "The Development and Evaluation of the Earth Gravitational Model 2008 (EGM2008)," *Journal of Geophysical Research: Solid Earth*, Vol. 117, No. B4, 2012. Coefficients as distributed by the International Centre for Global Earth Models (ICGEM): E. S. Ince et al., "ICGEM – 15 Years of Successful Collection and Distribution of Global Gravitational Models, Associated Services, and Future Plans," *Earth System Science Data*, Vol. 11, No. 2, 2019, pp. 647-674. The code's J2, J5 and J6 equal the unnormalized EGM96 zonal coefficients; its J3 and J4 equal the EGM2008 (tide-free) ones. Its GM and reference radius are the WGS 84 values above, not those of either model.
     - `EGM2008, doi:10.1029/2011JB008916 <https://doi.org/10.1029/2011JB008916>`__; `ICGEM, doi:10.5194/essd-11-647-2019 <https://doi.org/10.5194/essd-11-647-2019>`__; `ICGEM model list <https://icgem.gfz-potsdam.de/tom_longtime>`__
   * - TDB − TT (barycentric dynamical time minus terrestrial time)
     - ``utc_jd_to_tdb_jd``
     - G\. H. Kaplan, *The IAU Resolutions on Astronomical Reference Systems, Time Scales, and Earth Rotation Models*, U.S. Naval Observatory Circular No. 179, 2005, eq. 2.6. GenADCS keeps two periodic terms.
     - `arXiv:astro-ph/0602086 <https://arxiv.org/abs/astro-ph/0602086>`__
   * - Gravitational parameters of the Sun and the Moon
     - ``lunisolar``
     - Table 1 of W. M. Folkner, J. G. Williams, and D. H. Boggs, "The Planetary and Lunar Ephemeris DE 421," *IPN Progress Report* 42-178 (2009): GM of the Sun 132 712 440 040.944 km\ :sup:`3`/s\ :sup:`2`, GM of the Moon 4902.800076 km\ :sup:`3`/s\ :sup:`2`. The constants in the code have no recorded source and differ from this table by 1.7e-10 (Sun) and 4.2e-4 (Moon), relative.
     - `IPN Progress Report 42-178 <https://ipnpr.jpl.nasa.gov/progress_report/42-178/178C.pdf>`__
   * - Conical shadow (eclipse) model
     - ``eclipse_state``; viewer ``shadow_factor``
     - O\. Montenbruck and E. Gill, *Satellite Orbits*, Springer, 2000, chapter 3 ("Force Model").
     - `doi:10.1007/978-3-642-58351-3 <https://doi.org/10.1007/978-3-642-58351-3>`__
   * - Solar radiation pressure constants
     - ``srp_model/projected_area``
     - The solar irradiance of 1361 W/m\ :sup:`2` at 1 au is the nominal total solar irradiance of IAU 2015 Resolution B3: A. Prša et al., "Nominal Values for Selected Solar and Planetary Quantities: IAU 2015 Resolution B3," *The Astronomical Journal*, Vol. 152, No. 2, 41, 2016. The same resolution gives the nominal solar radius, 695 700 km, which the viewer uses. The force and sensor models use 696 340 km, which has no recorded source.
     - `doi:10.3847/0004-6256/152/2/41 <https://doi.org/10.3847/0004-6256/152/2/41>`__

Viewer
------

.. list-table::
   :header-rows: 1
   :widths: 20 20 45 15

   * - Method
     - Code
     - Original citation
     - Reference
   * - Atmosphere rendering
     - ``viewer/assets/atmosphere.py``, ``atmosphere.gdshaderinc``
     - Transmittance and multiple-scattering tables: S. Hillaire, "A Scalable and Production Ready Sky and Atmosphere Rendering Technique," *Computer Graphics Forum*, Vol. 39, No. 4, 2020, pp. 13-22. Transmittance table parameterization: E. Bruneton, "Precomputed Atmospheric Scattering: a New Implementation," 2017. Rayleigh and Mie scattering in the shader: S. O'Neil, "Accurate Atmospheric Scattering," chapter 16 of *GPU Gems 2*, M. Pharr (ed.), Addison-Wesley, 2005.
     - `Hillaire, doi:10.1111/cgf.14050 <https://doi.org/10.1111/cgf.14050>`__; `Bruneton (2017) <https://ebruneton.github.io/precomputed_atmospheric_scattering/>`__; `GPU Gems 2, chapter 16 <https://developer.nvidia.com/gpugems/gpugems2/part-ii-shading-lighting-and-shadows/chapter-16-accurate-atmospheric-scattering>`__
