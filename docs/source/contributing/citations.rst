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
     - :doc:`Lovera <../backends/hardware/controllers>`
     - M\. Lovera and A. Astolfi, "Global Magnetic Attitude Control of Inertially Pointing Spacecraft," *Journal of Guidance, Control, and Dynamics*, Vol. 28, No. 5, 2005, pp. 1065-1072.
     - `doi:10.2514/1.11844 <https://doi.org/10.2514/1.11844>`__
   * - Wisniewski sliding mode magnetic control
     - :doc:`Wisniewski <../backends/hardware/controllers>`
     - R\. Wisniewski, "Sliding Mode Attitude Control for Magnetic Actuated Satellite," *IFAC Proceedings Volumes*, Vol. 31, No. 21, 1998, pp. 179-184.
     - `doi:10.1016/S1474-6670(17)41076-7 <https://doi.org/10.1016/S1474-6670(17)41076-7>`__
   * - Hogan-Schaub continuous momentum dumping
     - :doc:`HoganSchaubManagement <../backends/hardware/controllers>`
     - E\. A. Hogan and H. Schaub, "Three-Axis Attitude Control Using Redundant Reaction Wheels with Continuous Momentum Dumping," *Journal of Guidance, Control, and Dynamics*, Vol. 38, No. 10, 2015, pp. 1865-1871.
     - `doi:10.2514/1.G000812 <https://doi.org/10.2514/1.G000812>`__
   * - Magnetorquer-only spin-stabilized vector pointing (MagSpin)
     - :doc:`MagSpin <../backends/hardware/controllers>`
     - Algorithm 1 of Fisch, Cachim, Holliday, Ventura, Lourenço and Manchester, IEEE Aerospace Conference, 2026.
     - (conference paper)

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
     - W\. M. Folkner, J. G. Williams, and D. H. Boggs, *The Planetary and Lunar Ephemeris DE421*, JPL IOM 343.R-08-003 (2008). GenADCS reads the JPL kernel with its own Numba code.
     - `JPL DE421 references <https://iaaras.ru/en/dept/ephemeris/online/references/>`__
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
     - DTU Space geomagnetic field model team, CHAOS-8.7 core and lithospheric coefficient data.
     - `CHAOS-8.7 data, Zenodo record 22959079 <https://zenodo.org/records/22959079>`__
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
   * - Wahba's problem (the loss every single-frame method minimises)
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

Citations for the EKF, MEKF, UKF, square-root UKF and batched UKF
implementations (:doc:`../backends/hardware/estimator`) should be added here
once the formulations they follow are recorded in the code.

.. list-table::
   :header-rows: 1
   :widths: 20 20 45 15

   * - Model
     - Documentation
     - Original citation
     - Paper
   * - Censored (clipped) coarse Sun sensor update
     - :doc:`Estimator <../backends/hardware/estimator>`
     - B\. Allik, C. Miller, M. J. Piovoso and R. Zurakowski, "The Tobit Kalman Filter: An Estimator for Censored Measurements," *IEEE Transactions on Control Systems Technology*, Vol. 24, No. 1, 2016, pp. 365-371. GenADCS clips the noise-free reading and adds the noise afterwards, as its sensor does, and bounds the step for wide priors; see the estimator page.
     - `doi:10.1109/TCST.2015.2432155 <https://doi.org/10.1109/TCST.2015.2432155>`__
