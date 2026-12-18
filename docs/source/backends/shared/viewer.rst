Viewer
======

``GenADCS.backends.shared.viewer`` converts ``SimulationResult`` objects into
``.vizlog`` directories, launches the 3-D viewer, and renders offline videos.

Install the optional asset, mesh and video tools from the repository
root with ``python -m pip install -e ".[viewer]"``. For the Godot binary and
interactive controls, see :doc:`/learning_genadcs/viewer`. You can export
and read a log without launching Godot.

Set ``ResultsFormat(AOCS_torque=True)`` to show delivered actuator torque.
If the recording lacks this field, the viewer can reconstruct commands
for wheels and magnetorquers, but cannot reconstruct thruster torque.
Check the provenance of ``tau_act_body`` in the log manifest. When sources
differ between satellites, ``actuator_torque_by_run`` names each source.

Choose a fresh filename when rendering a video. For ``orbit.mp4``, the
renderer also writes ``orbit.json``, so keep your job settings in a file
with a different name. Existing videos, frame files and metadata are
protected. A PNG output directory may contain unrelated files.

.. toctree::
   :maxdepth: 1

   /viz/vizlog_v1
   /viz/protocol_v1

.. autofunction:: GenADCS.backends.shared.viewer.viewer

.. autofunction:: GenADCS.backends.shared.viewer.results_to_vizlog

.. autoclass:: GenADCS.backends.shared.viewer.render.RenderJob
   :members:
   :undoc-members: false
   :show-inheritance:

.. autoclass:: GenADCS.backends.shared.viewer.render.CameraKey
   :members:
   :undoc-members: false
   :show-inheritance:

.. autofunction:: GenADCS.backends.shared.viewer.render.render_video
