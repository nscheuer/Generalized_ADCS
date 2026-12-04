Simulation Result
=================

``GenADCS.backends.shared.simulationresult`` defines the common result schema
returned by ``simulate()`` across all backends, along with ``ResultsFormat`` to
select which fields are recorded.

.. autoclass:: GenADCS.backends.shared.simulationresult.SimulationResult
   :members:
   :undoc-members: false
   :show-inheritance:

.. autoclass:: GenADCS.backends.shared.simulationresult.SatelliteResult
   :members:
   :undoc-members: false
   :show-inheritance:

.. autoclass:: GenADCS.backends.shared.simulationresult.ResultsFormat
   :members:
   :undoc-members: false
   :show-inheritance:

.. autofunction:: GenADCS.backends.shared.simulationresult.record.record_samples
