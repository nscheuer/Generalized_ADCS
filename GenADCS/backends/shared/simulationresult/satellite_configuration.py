"""Snapshots of the hardware configuration used by a simulation.

The snapshot is the satellite block of
:mod:`GenADCS.backends.shared.simulationresult.configuration.satellite_codec`.
Nothing in it is pickled.
"""


def from_satellite(satellite, backend=None, environment=None):
    """Return the satellite block of ``satellite``.

    A satellite with a part that cannot be stored exactly still gets a block:
    the parts that could be stored, and ``"unsaved"`` saying what was not.
    :func:`to_satellite` refuses such a block unless ``partial=True``.
    """
    from .configuration import run, satellite_codec

    if run.snapshot_taken():
        # simulate() took the block on entry, before the run changed the
        # satellite, and puts it on the result in place of this one.
        return {}
    return satellite_codec.snapshot(satellite, backend)


def to_satellite(config, backend=None, partial=False):
    """Rebuild the satellite saved in ``config``.

    The satellite is rebuilt with the classes it was built with (the backend
    recorded in the block), which reproduces the run exactly; ``backend`` is
    used for blocks that do not record it. ``partial=True`` rebuilds what was
    stored of a block marked ``"unsaved"``.
    """
    from .configuration import satellite_codec

    return satellite_codec.decode_satellite(config, None, partial=partial, default_backend=backend)


def saved_part(config, key):
    """Return the saved ``"adcs_state_machine"`` or ``"obc"`` as Python-backend objects.

    Plotting and the viewer read mode tables from it whatever backend ran.
    """
    from .configuration import satellite_codec

    satellite = satellite_codec.decode_satellite(config, "Python", partial=True)
    if key == "adcs_state_machine":
        return satellite.adcs.state_machine
    if key == "obc":
        return satellite.obc
    raise KeyError(key)
