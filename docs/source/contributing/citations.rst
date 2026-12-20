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

Aerodynamic models
------------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 45 15

   * - Model
     - Documentation
     - Original citation
     - Reference
   * - Sentman free-molecular flat-plate drag
     - :doc:`Drag model <../backends/dynamics/drag_model>`
     - L\. H. Sentman, *Free Molecule Flow Theory and Its Application to the Determination of Aerodynamic Forces*, Lockheed Missiles and Space Co., Sunnyvale, CA, report LMSC-448514, 1 October 1961 (DTIC AD0265409).
     - `doi:10.21236/AD0265409 <https://doi.org/10.21236/AD0265409>`__
   * - Sentman coefficients with diffuse re-emission and energy accommodation
     - :doc:`Drag model <../backends/dynamics/drag_model>`
     - K\. Moe and M. M. Moe, "Gas-surface interactions and satellite drag coefficients," *Planetary and Space Science*, Vol. 53, No. 8, 2005, pp. 793-801.
     - `doi:10.1016/j.pss.2005.03.005 <https://doi.org/10.1016/j.pss.2005.03.005>`__
   * - Flat-plate Sentman equations as implemented
     - :doc:`Drag model <../backends/dynamics/drag_model>`
     - E\. Doornbos, "Satellite Dynamics and Non-Gravitational Force Modelling," Chapter 3 of *Thermospheric Density and Wind Determination from Satellite Dynamics*, Springer Theses, Springer, Berlin, 2012, pp. 59-89.
     - `doi:10.1007/978-3-642-25129-0_3 <https://doi.org/10.1007/978-3-642-25129-0_3>`__
   * - Error function in the Rust backend (rational Chebyshev approximations)
     - :doc:`Drag model <../backends/dynamics/drag_model>`
     - W\. J. Cody, "Rational Chebyshev Approximations for the Error Function," *Mathematics of Computation*, Vol. 23, No. 107, 1969, pp. 631-637. Coefficients as in Cody's CALERF routine: W. J. Cody, "Algorithm 715: SPECFUN, a Portable FORTRAN Package of Special Function Routines and Test Drivers," *ACM Transactions on Mathematical Software*, Vol. 19, No. 1, 1993, pp. 22-30.
     - `doi:10.1090/S0025-5718-1969-0247736-4 <https://doi.org/10.1090/S0025-5718-1969-0247736-4>`__; `doi:10.1145/151271.151273 <https://doi.org/10.1145/151271.151273>`__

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
   * - Wisniewski sliding-mode magnetic control
     - :doc:`Wisniewski <../backends/hardware/controllers/wisniewski>`
     - R\. Wisniewski, "Sliding Mode Attitude Control for Magnetic Actuated Satellite," *IFAC Proceedings Volumes*, Vol. 31, No. 21, 1998, pp. 179-184. The same law as GenADCS 0.2.2.
     - `doi:10.1016/S1474-6670(17)41076-7 <https://doi.org/10.1016/S1474-6670(17)41076-7>`__
   * - WisniewskiPD constant-gain magnetic control
     - :doc:`WisniewskiPD <../backends/hardware/controllers/wisniewski_pd>`
     - GenADCS's constant-gain variant, the unit-field law :math:`\mathbf{m} = \hat{\mathbf{B}} \times (-K_p \mathbf{e} - K_d \boldsymbol{\omega}_e)`. Related work on fully magnetic attitude control: R. Wisniewski and M. Blanke, "Fully Magnetic Attitude Control for Spacecraft Subject to Gravity Gradient," *Automatica*, Vol. 35, No. 7, 1999, pp. 1201-1214.
     - `doi:10.1016/S0005-1098(99)00021-7 <https://doi.org/10.1016/S0005-1098(99)00021-7>`__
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
   * - Gravitational parameters of the Sun and Moon
     - ``LunisolarForceModel``
     - Moon: :math:`4902.800076\ \mathrm{km^3/s^2}`, Table 1 of Folkner, Williams, and Boggs (2009), above. Sun: :math:`1.32712440018 \times 10^{20}\ \mathrm{m^3/s^2}`, from the constants ``GMS`` and ``AU`` in the header of JPL DE405 (E. M. Standish, "JPL Planetary and Lunar Ephemerides, DE405/LE405," JPL IOM 312.F-98-048, 1998); the DE421 value is :math:`1.7 \times 10^{-10}` larger.
     - `IPN Progress Report 42-178 <https://ipnpr.jpl.nasa.gov/progress_report/42-178/178C.pdf>`__; `DE405 header <https://ssd.jpl.nasa.gov/ftp/eph/planets/ascii/de405/header.405>`__
   * - IGRF geomagnetic field
     - ``IGRF14``
     - International Association of Geomagnetism and Aeronomy, *IGRF-14* (2024), coefficient dataset. Also cite C. Beggan et al., "International geomagnetic reference field: the fourteenth generation," *Earth, Planets and Space*, 78, 127 (2026).
     - `IGRF-14 coefficient dataset, doi:10.5281/zenodo.14012302 <https://doi.org/10.5281/zenodo.14012302>`__; `IGRF-14 paper, doi:10.1186/s40623-025-02360-0 <https://doi.org/10.1186/s40623-025-02360-0>`__
   * - Earth gravity field: GM, reference radius and zonal harmonics J2 to J6
     - ``Earth``, ``JGravityModel``, ``ZonalForceModel``
     - N\. K. Pavlis, S. A. Holmes, S. C. Kenyon and J. K. Factor, "The Development and Evaluation of the Earth Gravitational Model 2008 (EGM2008)," *Journal of Geophysical Research: Solid Earth*, 117, B04406 (2012). Tide-free coefficient file as distributed by ICGEM, with the model's own :math:`GM = 3.986004415 \times 10^{14}\ \mathrm{m^3/s^2}` and :math:`R = 6378136.3` m; :math:`J_n = -\sqrt{2n+1}\,\bar{C}_{n0}`. The same GM is the TT-compatible value of G. Petit and B. Luzum (eds.), *IERS Conventions (2010)*, IERS Technical Note 36, sections 1.2 and 6.1. Altitude and geometry use the WGS 84 semi-major axis, 6378137 m.
     - `doi:10.1029/2011JB008916 <https://doi.org/10.1029/2011JB008916>`__; `ICGEM <https://icgem.gfz-potsdam.de/tom_longtime>`__; `IERS Conventions (2010), Chapter 6 <https://iers-conventions.obspm.fr/content/chapter6/icc6.pdf>`__
   * - World Magnetic Model
     - ``WMM``
     - NOAA NCEI Geomagnetic Modeling Team; British Geological Survey. 2024: *World Magnetic Model 2025*. NOAA National Centers for Environmental Information. (NOAA is the U.S. National Oceanic and Atmospheric Administration; NCEI is its National Centers for Environmental Information.)
     - `doi:10.25921/aqfd-sd83 <https://doi.org/10.25921/aqfd-sd83>`__; `NOAA WMM 2025 <https://www.ncei.noaa.gov/products/world-magnetic-model>`__
   * - TDB − TT (barycentric dynamical time minus terrestrial time)
     - ``tt_jd_to_tdb_jd``, ``utc_jd_to_tdb_jd``
     - G\. H. Kaplan, *The IAU Resolutions on Astronomical Reference Systems, Time Scales, and Earth Rotation Models*, U.S. Naval Observatory Circular No. 179, 2005, eq. 2.6.
       GenADCS uses the annual and semiannual coefficients in
       :math:`0.001657 \sin g + 0.000014 \sin 2g` seconds, with its own
       approximation for the Earth's mean anomaly :math:`g`.
       Replacing the former 22 microsecond coefficient of :math:`\sin 2g`
       with 14 changes the formula by at most 8 microseconds. The conversion
       returns one double-precision Julian date. Near J2000, adjacent dates
       are about 40.23 microseconds apart, so a smaller shift can change
       the rounded result by one step. This describes the time argument of
       the ephemeris. A spacecraft position error requires a propagation comparison.
     - `arXiv:astro-ph/0602086 <https://arxiv.org/abs/astro-ph/0602086>`__
   * - CHAOS-8.7 internal geomagnetic field
     - ``CHAOS8``
     - C\. Kloss, C. C. Finlay, N. Olsen, L. Tøffner-Clausen, N. Gillet and A. Grayver, "The CHAOS-8 geomagnetic field model," *Earth, Planets and Space*, 78, 21 (2026). Coefficient data: CHAOS-8.7 (CC BY 4.0).
     - `CHAOS-8 paper, doi:10.1186/s40623-025-02352-0 <https://doi.org/10.1186/s40623-025-02352-0>`__; `CHAOS-8.7 data, doi:10.5281/zenodo.22959079 <https://doi.org/10.5281/zenodo.22959079>`__
   * - Earth rotation rate
     - ``EARTH_ROTATION_RATE_RAD_S``
     - National Imagery and Mapping Agency, *Department of Defense World Geodetic System 1984: Its Definition and Relationships with Local Geodetic Systems*, NIMA TR8350.2, 3rd ed., Amendment 1 (2000), eq. 3-6 and Table 3.1: :math:`\omega = 7.292115 \times 10^{-5}` rad/s. The same value is in G. Petit and B. Luzum (eds.), *IERS Conventions (2010)*, IERS Technical Note 36, Table 1.2 (GRS80).
     - `IERS Conventions (2010), Chapter 1 <https://iers-conventions.obspm.fr/content/chapter1/icc1.pdf>`__
   * - NRLMSISE-00 neutral atmosphere
     - ``NRLMSISE00``
     - J\. M. Picone, A. E. Hedin, D. P. Drob, and A. C. Aikin, "NRLMSISE-00 empirical model of the atmosphere: Statistical comparisons and scientific issues," *J. Geophys. Res.*, 107(A12), 1468 (2002). Developed at the U.S. Naval Research Laboratory (NRL). Implementations: the C++ backend compiles D. Brodowski's C translation of the NRL Fortran code (NRLMSISE-00 C source code package, release 20041227); the Python backend is adapted from the Python transcription of that C code in N. Donatelli's port of the NRL Tracker Component Library; the Rust backend uses the ``nrlmsise00`` crate.
     - `doi:10.1029/2002JA009430 <https://doi.org/10.1029/2002JA009430>`__; `C package <https://git.linta.de/~brodo/nrlmsise-00.git>`__; `Python port <https://github.com/nedonatelli/TCL>`__
   * - Tabulated SMAD atmosphere
     - ``SMADAtmosphere``
     - J\. R. Wertz and W. J. Larson (eds.), *Space Mission Analysis and Design*, 3rd ed., Space Technology Library vol. 8, Microcosm Press (Torrance) and Kluwer Academic Publishers (Dordrecht), 1999, ISBN 978-0-7923-5901-2 (hardcover), 1-881883-10-8 (paperback). The 25 reference densities from 0 to 1000 km are the table GenADCS 0.2.2 shipped; the book's table and page for these values are not yet recorded here. GenADCS interpolates ln(density) linearly in altitude.
     - `Open Library record, ISBN 9780792359012 <https://openlibrary.org/isbn/9780792359012>`__
   * - Geomagnetic Kp and Ap indices (recorded space weather)
     - ``SpaceWeather``
     - J\. Matzka, C. Stolle, Y. Yamazaki, O. Bronkalla, and A. Morschhauser, "The Geomagnetic Kp Index and Derived Indices of Geomagnetic Activity," *Space Weather*, 19(5), e2020SW002641 (2021). Data from GFZ German Research Centre for Geosciences (CC BY 4.0), compiled with F10.7 in CelesTrak's ``SW-All.csv`` (T. S. Kelso).
     - `doi:10.1029/2020SW002641 <https://doi.org/10.1029/2020SW002641>`__; `CelesTrak space-weather format <https://celestrak.org/SpaceData/SpaceWx-format.php>`__
   * - 10.7 cm solar radio flux (recorded space weather)
     - ``SpaceWeather``
     - K\. F. Tapping, "The 10.7 cm solar radio flux (F10.7)," *Space Weather*, 11(7), 394-406 (2013). Measured by the National Research Council Canada and Natural Resources Canada.
     - `doi:10.1002/swe.20064 <https://doi.org/10.1002/swe.20064>`__
   * - Solar radius of the eclipse and Sun-visibility tests
     - ``SUN_RADIUS_M``
     - International Astronomical Union, "Resolution B3 on Recommended Nominal Conversion Constants for Selected Solar and Planetary Properties," XXIXth General Assembly (2015): nominal solar radius :math:`6.957 \times 10^8` m.
     - `arXiv:1510.07674 <https://arxiv.org/abs/1510.07674>`__
   * - Bright Star Catalogue
     - ``StarCatalogue.bright_star``
     - D\. Hoffleit and W. H. Warren Jr., *The Bright Star Catalogue, 5th Revised Edition (Preliminary Version)*, Yale University Observatory (1991), distributed by the CDS as catalogue V/50. GenADCS bundles the CDS ``catalog`` file unchanged and credits the authors and the CDS. The 30-star default catalogue is GenADCS 0.2.2's table. Star directions from right ascension and declination, and the Earth-disc occlusion test, follow D. A. Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed., Microcosm Press (2013).
     - `HEASARC BSC5P description <https://heasarc.gsfc.nasa.gov/w3browse/star-catalog/bsc5p.html>`__
   * - Star-tracker exclusion cones
     - ``AutonomousStarTracker`` (``moon_exclusion_half_angle``, ``min_stars``)
     - C\. C. Liebe, "Accuracy performance of star trackers - a tutorial," *IEEE Transactions on Aerospace and Electronic Systems*, Vol. 38, No. 2, 2002, pp. 587-599.
     - `doi:10.1109/TAES.2002.1008988 <https://doi.org/10.1109/TAES.2002.1008988>`__

Dynamics models and test references
-----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 45 15

   * - Model
     - Documentation
     - Original citation
     - Reference
   * - Constant torque and body-fixed force (Euler's equation, torque about the center of mass)
     - :doc:`Constant torque <../backends/dynamics/constant_torque_model>`, :doc:`Body-fixed force <../backends/dynamics/body_fixed_force_model>`
     - F\. L. Markley and J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination and Control*, Springer, New York, 2014, Chapter 3 (attitude kinematics and dynamics).
     - `doi:10.1007/978-1-4939-0802-8 <https://doi.org/10.1007/978-1-4939-0802-8>`__
   * - Relative motion under constant thrust (test reference for the leak force)
     - :doc:`Body-fixed force <../backends/dynamics/body_fixed_force_model>`
     - W\. H. Clohessy and R. S. Wiltshire, "Terminal Guidance System for Satellite Rendezvous," *Journal of the Aerospace Sciences*, Vol. 27, No. 9, 1960, pp. 653-658.
     - `doi:10.2514/8.8704 <https://doi.org/10.2514/8.8704>`__

Orbit propagation
-----------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 45 15

   * - Model
     - Documentation
     - Original citation
     - Paper
   * - SGP4/SDP4 two-line element propagation (WGS-72, improved mode)
     - :doc:`Orbital Propagators <../backends/propagation/orbital_propagators>`
     - D\. A. Vallado, P. Crawford, R. Hujsak and T. S. Kelso, "Revisiting Spacetrack Report #3," AIAA/AAS Astrodynamics Specialist Conference and Exhibit, Keystone, Colorado, 2006, AIAA 2006-6753. The three backends port the paper's reference code; the port's structure also follows its MIT-licensed Python translation, python-sgp4 (B. Rhodes), whose licence notice is kept in the kernel sources. The verification cases (SGP4-VER.TLE, tcppver.out) are read from the sgp4 test package and not bundled.
     - `doi:10.2514/6.2006-6753 <https://doi.org/10.2514/6.2006-6753>`__

Sensor models
-------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 45 15

   * - Model
     - Class
     - Original citation
     - Paper
   * - Earth albedo (earthshine) on a coarse Sun sensor
     - ``CoarseSunSensor`` (``albedo``)
     - D\. D. V. Bhanderi and T. Bak, "Modeling Earth Albedo for Satellites in Earth Orbit," *AIAA Guidance, Navigation, and Control Conference and Exhibit*, 2005, AIAA 2005-6465. GenADCS uses the point-Earth approximation of GenADCS 0.2.2 (the Earth seen as one Lambertian point at the sub-satellite point), not this paper's integration over the visible disc.
     - `doi:10.2514/6.2005-6465 <https://doi.org/10.2514/6.2005-6465>`__
   * - Global mean Bond albedo of about 0.3
     - ``CoarseSunSensor`` (``albedo``)
     - G\. L. Stephens, D. O'Brien, P. J. Webster, P. Pilewski, S. Kato and J. Li, "The albedo of Earth," *Reviews of Geophysics*, Vol. 53, No. 1, 2015, pp. 141-163.
     - `doi:10.1002/2014RG000449 <https://doi.org/10.1002/2014RG000449>`__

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
   * - Recursive QUEST (REQUEST), ``AttitudeREQUEST``
     - I\. Y. Bar-Itzhack, "REQUEST: A Recursive QUEST Algorithm for Sequential Attitude Determination," *Journal of Guidance, Control, and Dynamics*, Vol. 19, No. 5, 1996, pp. 1034-1038. GenADCS fades the weight sum with the memory (``m <- rho m + dm``), where the paper's summary stores ``m + dm``; the two agree for ``rho = 1``.
     - `doi:10.2514/3.21742 <https://doi.org/10.2514/3.21742>`__
   * - Survey of single-frame attitude estimators
     - F\. L. Markley and D. Mortari, "Quaternion Attitude Estimation Using Vector Observations," *Journal of the Astronautical Sciences*, Vol. 48, No. 2-3, 2000, pp. 359-380.
     - `doi:10.1007/BF03546284 <https://doi.org/10.1007/BF03546284>`__

Orbit elements
--------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 45 15

   * - Method
     - Documentation
     - Original citation
     - Source
   * - Keplerian elements to and from Cartesian state (COE2RV, RV2COE)
     - :doc:`OrbitalState <../backends/state/orbital_state>`
     - D\. A. Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed., Microcosm Press, Hawthorne, CA, 2013, Algorithms 9 and 10 and Example 2-6 (ISBN 978-1-881883-18-0). The singular-orbit convention (undefined angles set to zero) is GenADCS's own, kept from 0.2.2.
     - (book); `errata <https://celestrak.org/software/vallado/ErrataVer4.pdf>`__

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
     - ``AttitudeMEKF``, ``AugmentedAttitudeMEKF``; the attitude block of ``AttitudeEstimate`` (estimate handoff between estimators)
     - F\. L. Markley, "Attitude Error Representations for Kalman Filtering," *Journal of Guidance, Control, and Dynamics*, Vol. 26, No. 2, 2003, pp. 311-317.
     - `doi:10.2514/2.5048 <https://doi.org/10.2514/2.5048>`__
   * - Conditioning a raw magnetometer residual on its radial noise
     - ``AttitudeEKF``, ``AttitudeMEKF``, ``AugmentedAttitudeMEKF`` with a known magnetic bias
     - M\. D. Shuster, "Kalman Filtering of Spacecraft Attitude and the QUEST Model" (1990), and Y. Cheng, J. L. Crassidis and F. L. Markley, "Attitude Estimation for Large Field-of-View Sensors" (unit directions). For the raw three-axis noise model, see the conditional covariance derivation in :doc:`../backends/hardware/estimator`.
     - `Shuster's summary <https://malcolmdshuster.com/comm_1990d_J_kfq.pdf>`__ and `NASA technical report <https://ntrs.nasa.gov/citations/20050243607>`__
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
     - All unscented (UKF) and square-root unscented (SRUKF) classes
     - J\. L. Crassidis and F. L. Markley, "Unscented Filtering for Spacecraft Attitude Estimation," *Journal of Guidance, Control, and Dynamics*, Vol. 26, No. 4, 2003, pp. 536-542.
     - `doi:10.2514/2.5102 <https://doi.org/10.2514/2.5102>`__
   * - Related work on unscented filtering with quaternions and on manifolds
     - All unscented (UKF) and square-root unscented (SRUKF) classes
     - E\. Kraft, "A Quaternion-Based Unscented Kalman Filter for Orientation Tracking," *Sixth International Conference of Information Fusion*, 2003, pp. 47-54. C. Hertzberg, R. Wagner, U. Frese and L. Schröder, "Integrating Generic Sensor Fusion Algorithms with Sound State Representations through Encapsulation of Manifolds," *Information Fusion*, Vol. 14, No. 1, 2013, pp. 57-77.
     - `doi:10.1109/ICIF.2003.177425 <https://doi.org/10.1109/ICIF.2003.177425>`__; `doi:10.1016/j.inffus.2011.08.003 <https://doi.org/10.1016/j.inffus.2011.08.003>`__
   * - Rigid-body process model and left-error state transition of the plain filters (``propagation="dynamics"``)
     - ``AttitudeEKF``, ``AttitudeMEKF``, ``AttitudeSequentialUKF``, ``AttitudeBatchedUKF``, ``AttitudeSequentialSRUKF``
     - F\. L. Markley and J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination and Control*, Springer, New York, 2014.
     - `doi:10.1007/978-1-4939-0802-8 <https://doi.org/10.1007/978-1-4939-0802-8>`__
   * - Covariance reset after folding the attitude correction into the quaternion
     - ``AttitudeMEKF``, ``AugmentedAttitudeMEKF``
     - M\. W. Mueller, M. Hehn and R. D'Andrea, "Covariance Correction Step for Kalman Filtering with an Attitude," *Journal of Guidance, Control, and Dynamics*, Vol. 40, No. 9, 2017, pp. 2301-2306. GenADCS uses the first-order form :math:`\mathbf{I} + \tfrac{1}{2}[\delta\boldsymbol{\theta}\times]` on the attitude block.
     - `doi:10.2514/1.G000848 <https://doi.org/10.2514/1.G000848>`__
   * - Constant-rate process noise (``propagation="constant_rate"``): continuous white noise angular acceleration of spectral density ``acceleration_psd``
     - All attitude filters with ``propagation="constant_rate"``
     - Y\. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley, 2001, ch. 6 (continuous white noise acceleration model), applied per axis to the attitude error and the body rate.
     - `doi:10.1002/0471221279 <https://doi.org/10.1002/0471221279>`__
   * - Van Loan discretization of the process noise
     - The plain filters with ``propagation="dynamics"`` (``process_model``, ``van_loan_discretize``); the helper ``zero_order_hold_noise`` for an input held over a step
     - C\. F. Van Loan, "Computing Integrals Involving the Matrix Exponential," *IEEE Transactions on Automatic Control*, Vol. 23, No. 3, 1978, pp. 395-404.
     - `doi:10.1109/TAC.1978.1101743 <https://doi.org/10.1109/TAC.1978.1101743>`__
   * - Scaling-and-squaring Pade(13) matrix exponential
     - ``matrix_exponential`` (all three backends)
     - N\. J. Higham, "The Scaling and Squaring Method for the Matrix Exponential Revisited," *SIAM Journal on Matrix Analysis and Applications*, Vol. 26, No. 4, 2005, pp. 1179-1193.
     - `doi:10.1137/04061101X <https://doi.org/10.1137/04061101X>`__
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

The unscented filters differ from Crassidis and Markley (2003). The body
rate is part of the state and the gyro is a measurement, instead of the gyro
driving the propagation. The attitude error is a rotation vector, not the
generalized Rodrigues parameters of USQUE, and the process noise is
additive.

Orbit estimation
----------------

The orbit estimators are described in :doc:`../backends/hardware/orbit_estimator`.

.. list-table::
   :header-rows: 1
   :widths: 20 20 45 15

   * - Method
     - Class
     - Original citation
     - Paper
   * - Orbit EKF: point-mass and J2 dynamics, their gravity gradient and the variational (state transition) equations
     - ``OrbitEKF``
     - O\. Montenbruck and E. Gill, *Satellite Orbits: Models, Methods and Applications*, Springer, Berlin, 2000.
     - `doi:10.1007/978-3-642-58351-3 <https://doi.org/10.1007/978-3-642-58351-3>`__
   * - Sequential (Kalman) orbit determination
     - ``OrbitEKF``, ``OrbitGNSS``
     - B\. D. Tapley, B. E. Schutz and G. H. Born, *Statistical Orbit Determination*, Elsevier Academic Press, 2004.
     - `doi:10.1016/B978-0-12-683630-1.X5019-X <https://doi.org/10.1016/B978-0-12-683630-1.X5019-X>`__
   * - Normalized estimation error squared (NEES) consistency test, used by the orbit estimator tests
     - ``OrbitEKF``, ``OrbitGNSS``
     - Y\. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley, 2001, sec. 5.4.
     - `doi:10.1002/0471221279 <https://doi.org/10.1002/0471221279>`__
   * - Earth rotation angle, the independent reference for the ECEF-axis noise rotation in the tests
     - ``OrbitGNSS``, ``OrbitEKF`` (``measurement_noise_frame="ecef"``)
     - G\. Petit and B. Luzum (eds.), *IERS Conventions (2010)*, IERS Technical Note No. 36, Verlag des Bundesamts für Kartographie und Geodäsie, Frankfurt am Main, 2010, eq. 5.14.
     - `IERS Conventions Centre <https://iers-conventions.obspm.fr/>`__

Reference data used by tests
----------------------------

The tests use stored atmosphere and magnetic field values from the sources
below. The orbit tests integrate a separate force model with SciPy using
the tide-free EGM2008 coefficients and model radius cited above.

.. list-table::
   :header-rows: 1
   :widths: 20 20 45 15

   * - Reference
     - Checks
     - Source
     - Link
   * - NRLMSISE-00 official test output (17 cases)
     - ``NRLMSISE00`` core
     - D\. Brodowski, C release of NRLMSISE-00 (release 20151122), ``DOCUMENTATION`` section 7 "Testing Output", the output of ``nrlmsise-00_test.c``. The release notes report agreement with the official NRL Fortran package.
     - `NRLMSISE-00 C release <https://www.brodo.de/space/nrlmsise/>`__
   * - NRL Fortran NRLMSISE-00 through pymsis
     - ``NRLMSISE00`` on all backends
     - G\. Lucas, *pymsis* 0.13.0, a Python wrapper of the NRL MSIS Fortran models (``version=0`` is NRLMSISE-00).
     - `pymsis <https://github.com/SWxTREC/pymsis>`__
   * - CHAOS-8.7 through chaosmagpy
     - ``CHAOS8`` on all backends
     - C\. Kloss, *ChaosMagPy* 0.16, the DTU Space package for evaluating the CHAOS model, with the official ``CHAOS-8.7.mat``.
     - `ChaosMagPy <https://chaosmagpy.readthedocs.io/en/master/>`__, `CHAOS-8 model files <https://www.spacecenter.dk/files/magnetic-models/CHAOS-8/>`__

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
   * - WGS 84 ellipsoid for altitude and geometry
     - ``ecef_to_geodetic``, ``Earth``
     - National Imagery and Mapping Agency, *Department of Defense World Geodetic System 1984: Its Definition and Relationships with Local Geodetic Systems*, NIMA TR8350.2, 3rd ed., 4 July 1997, with Amendment 1 of 3 January 2000: semi-major axis 6 378 137.0 m, first eccentricity squared 6.69437999014e-3. The gravity model uses the EGM2008 parameters cited above.
     - `NIMA TR8350.2 (archived copy) <https://web.archive.org/web/20210301161832/https://earth-info.nga.mil/GandG/publications/tr8350.2/wgs84fin.pdf>`__; `IERS Conventions (2010), chapter 1 <https://iers-conventions.obspm.fr/content/chapter1/icc1.pdf>`__
   * - Gravitational parameters of the Sun and the Moon
     - ``lunisolar``
     - The Sun's GM is the DE405 value (header constants GMS and AU), and the Moon's GM 4902.800076 km\ :sup:`3`/s\ :sup:`2` is Table 1 of W. M. Folkner, J. G. Williams, and D. H. Boggs, "The Planetary and Lunar Ephemeris DE 421," *IPN Progress Report* 42-178 (2009). DE421 is the ephemeris these are used with; its solar GM is 1.7e-10 larger.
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
