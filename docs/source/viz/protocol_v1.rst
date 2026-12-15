Viewer stream protocol, version 1
=================================

The Python server listens on TCP. The viewer connects and sends
``CONNECT`` (6) with a UTF-8 JSON object containing the session
``token``, client name ``client`` and ``protocol`` set to 1. The server
replies with ``HELLO`` (1) carrying ``protocol``, ``mode``, ``manifest``
and ``scene``. See :doc:`vizlog_v1` for the channel descriptions.

Framing
-------

Read exactly 20 bytes for a little-endian header, then the indicated
payload. The Python struct format is ``<4sHHIQ``. Its fields in order are
the four bytes ``ADVZ``, protocol version 1 (uint16), message type
(uint16), payload byte length (uint32, maximum 64 MiB), and sequence
number (uint64). Lengths count bytes. Numeric channel data uses
little-endian float64. JSON payloads are UTF-8.

Messages
--------

A string prefix is a little-endian uint16 byte count followed by that
many UTF-8 bytes. Both data messages begin with a prefixed run ID.

* In ``playback``, ``BLOCK`` (2) carries the first row index and row
  count as two little-endian uint32 values after the ID. Then come the
  channels in manifest order, each as a contiguous row-major array of
  shape ``(count, width)``. All rows of the first channel precede all
  rows of the second.
* In ``live-broadcast`` and ``live-lockstep``, ``ROW`` (3) carries one
  row after the ID. Concatenate each channel's values in manifest order.
  Broadcast can drop older rows if the viewer falls behind. In lockstep
  the viewer returns an empty ``ACK`` (5) with the received row's sequence
  number in the header.
* ``END`` (4) with ``{"run_id": "sat_000"}`` ends that run. An empty
  JSON object ends the session's data.
* ``ERROR`` (7) carries a JSON object with a ``message``.
* ``ASSET`` (8) can follow the greeting. Read a prefixed file name, a
  little-endian uint32 metadata length, that many bytes of JSON metadata
  including ``kind`` and ``sha256``, then the file bytes.
* After playback, the viewer can send ``EPHEMERIS_QUERY`` (9) with a
  JSON ``t_s`` value in seconds since the log epoch. ``EPHEMERIS_STATE``
  (10) returns JSON with geocentric positions in **metres** and body
  orientations. The position channels of a log use kilometres.
