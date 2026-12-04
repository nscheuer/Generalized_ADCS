Viewer
======

``GenADCS.backends.shared.viewer`` converts ``SimulationResult`` objects into
``.vizlog`` files, launches the 3-D viewer, and renders offline videos.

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
