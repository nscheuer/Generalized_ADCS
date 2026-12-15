Viewer
======

``GenADCS.backends.shared.viewer`` converts ``SimulationResult`` objects into
``.vizlog`` directories, launches the 3-D viewer, and renders offline videos.

Install the optional asset, mesh and video tools from the repository
root with ``python -m pip install ".[viewer]"``. For the Godot binary and
interactive controls, see :doc:`/learning_genadcs/viewer`. You can export
and read a log without launching Godot.

The viewer reports spherical altitude by subtracting 6,378,137 m from the
distance to Earth’s center. ``AltitudePlot`` reports height above the WGS 84
ellipsoid. These heights can differ even at the same position.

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
