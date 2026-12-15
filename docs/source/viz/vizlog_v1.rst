Vizlog format, version 1
========================

A ``.vizlog`` is a directory. The exporter writes one run per satellite.
Use the recorded channel metadata to interpret its data. The positions
and attitude have different conventions from the simulation result.

.. code-block:: python

   from GenADCS.backends.shared.viewer.reader import VizLog

   log = VizLog.open("tumble.vizlog")
   run = log.run_ids[0]
   seconds = log.read(run, "t_s")[:, 0]
   metres = 1000 * log.read(run, "r_sc")

Files and layout
----------------

* ``manifest.json`` identifies ``format`` as ``adcs-vizlog`` and
  ``schema_version`` as 1. Add ``epoch.jd_tt_whole`` and ``epoch.jd_tt_frac``
  for the TT Julian date at time zero. ``epoch.iso_utc``, when present,
  represents the same instant in UTC.
* ``channels`` is an ordered array of descriptors. Each specifies a name,
  width in values per row, unit and frame. Read the actual width from
  the manifest, especially for optional channels such as wheel histories.
* Each entry in ``runs`` has a string ``id``. Check ``synthesized_channels``
  before treating a value as simulated data. For example, omitting
  position from the simulation result gives a placeholder orbit position.
* ``scene.json`` describes static geometry and overlays. Panel positions
  and dimensions are in metres, and axes and outward normals are in the
  body frame. Optional packaged mesh files live under ``assets/models/``.
* ``runs/<id>/rows.json`` gives ``complete`` and ``n_rows``. For an
  incomplete run the readable count is the minimum, over all channel
  files, of the file length divided by the row size and rounded down.
* ``runs/<id>/<name>.f64`` contains raw little-endian float64 values,
  without a header. Each channel has shape ``(n_rows, width)`` in row-major
  order. Value j of row i starts at byte ``8 * (i * width + j)``.

Required channels
-----------------

.. list-table::
   :header-rows: 1

   * - Name
     - Width
     - Values
   * - ``t_s``
     - 1
     - Elapsed seconds since the TT epoch.
   * - ``r_sc``, ``v_sc``
     - 3 each
     - Geocentric inertial position (km) and velocity (km/s).
   * - ``q_gcrs_body``
     - 4
     - Body to geocentric celestial reference system (GCRS) rotation.
   * - ``w_body``
     - 3
     - Body rate relative to GCRS in body axes (rad/s).
   * - ``r_sun``
     - 3
     - Geocentric Sun position in GCRS (km).
   * - ``q_itrs_gcrs``
     - 4
     - GCRS to Earth-fixed ITRS rotation.
   * - ``shadow_factor``
     - 1
     - Visible solar fraction from 0 in umbra to 1 in full sunlight.

Hamilton quaternions are scalar-first. ``q_A_B`` takes a vector expressed
in B into A. The exporter conjugates ``satellite_attitude`` to get
``q_gcrs_body`` and picks signs for continuity. The viewer converts
position and velocity to metres and metres per second when sampling.

See :doc:`protocol_v1` for streaming and :doc:`/backends/shared/simulationresult`
for the original simulation fields.
