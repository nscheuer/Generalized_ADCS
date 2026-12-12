"""Portable snapshots of the hardware configuration used by a simulation.

The snapshot is the versioned ``GenADCS.Satellite`` JSON block of
:mod:`GenADCS.backends.shared.runconfig.satellite_codec`; nothing in it is
pickled.
"""


def from_satellite(satellite, backend=None):
    """Return the satellite block of ``satellite``.

    A satellite with a part that cannot be saved exactly still gets a block:
    the parts that could be saved, and ``"unsaved"`` saying what was not.
    :func:`to_satellite` refuses such a block unless ``partial=True``.
    """
    from GenADCS.backends.shared.runconfig import satellite_codec

    return satellite_codec.snapshot(satellite, backend)


def to_satellite(config, backend=None, allow_custom=False, partial=False):
    """Rebuild the satellite saved in ``config``.

    The satellite is rebuilt with the classes it was built with (the backend
    recorded in the block), which reproduces the run exactly; ``backend`` is
    used for blocks that do not record it. ``allow_custom`` imports and runs
    custom classes named in the block (only for files you trust).
    ``partial=True`` rebuilds what was saved of a block marked ``"unsaved"``.
    """
    from GenADCS.backends.shared.runconfig import satellite_codec

    return satellite_codec.decode_satellite(config, None, allow_custom, partial=partial, default_backend=backend)


def saved_part(config, key):
    """Return the saved ``"adcs_state_machine"`` or ``"obc"`` as Python-backend objects.

    Plotting and the viewer read mode tables from it whatever backend ran.
    """
    from GenADCS.backends.shared.runconfig import satellite_codec

    satellite = satellite_codec.decode_satellite(config, "Python", partial=True)
    if key == "adcs_state_machine":
        return satellite.adcs.state_machine
    if key == "obc":
        return satellite.obc
    raise KeyError(key)
