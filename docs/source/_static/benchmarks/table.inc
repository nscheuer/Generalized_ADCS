.. list-table::
   :header-rows: 1
   :widths: 34 18 18 15 15

   * - Tool
     - Attitude + orbit [steps/s]
     - Orbit benchmark [steps/s]
     - Final position error (float64 floor) [µm]
     - Final attitude error [deg]
   * - **Generalized ADCS 3.0 · Rust**
     - 1,690,000
     - 1,950,000
     - 0.21
     - 1.1e-08
   * - **Generalized ADCS 3.0 · C++**
     - 1,390,000
     - 1,210,000
     - 0.21
     - 1.1e-08
   * - **Generalized ADCS 3.0 · Python (Numba)**
     - 120,000
     - 117,000
     - 0.21
     - 1.1e-08
   * - Generalized ADCS 2.x
     - 1,080
     - 8,160
     - 0.25
     - 3.2e-11
   * - Basilisk
     - 97,400
     - 79,400
     - 0.21
     - 1.1e-08
   * - Orekit
     - —
     - 654,000
     - 0.22
     - —
