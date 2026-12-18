"""Snapshots of the hardware configuration used by a simulation.

The snapshot is the satellite block of
:mod:`GenADCS.backends.shared.simulationresult.configuration.satellite_codec`.
Nothing in it is pickled.
"""


def _estimator_snapshot(estimator, backend):
    if estimator is None:
        return None
    if backend == "Rust":
        return {"type": type(estimator).__name__, "args": [_values(getattr(estimator, name))
                for name in ("quaternion", "rate", "covariance", "acceleration_psd")],
                "record": list(estimator.record)}
    from GenADCS.backends.python.hardware import CustomEstimator

    if isinstance(estimator, CustomEstimator):
        # Do not pickle the user's function, its closures or external resources.
        return {
            "type": "CustomEstimator",
            "quaternion": _values(estimator.quaternion),
            "rate": _values(estimator.rate),
            "covariance": _values(estimator.covariance),
            "params": _values(estimator.params),
            "state_size": estimator.state_size,
            "validate_covariance": estimator.validate_covariance,
            "record": sorted(estimator.record),
        }
    return _packed(estimator)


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
    return satellite_codec.snapshot(satellite, backend, environment)


def to_satellite(config, backend=None, partial=False):
    """Rebuild the satellite saved in ``config``, as it ran.

    A star tracker that took its sky from the environment gets that catalogue
    as its own, because a satellite rebuilt alone has no environment.

    The satellite is rebuilt with the classes it was built with (the backend
    recorded in the block), which reproduces the run exactly; ``backend`` is
    used for blocks that do not record it. ``partial=True`` rebuilds what was
    stored of a block marked ``"unsaved"``.
    """
    from .configuration import satellite_codec

    return satellite_codec.decode_satellite(config, None, partial=partial, default_backend=backend,
                                            environment_catalogue=True)


#: What reading the mode tables of an incomplete or older saved configuration can raise.
#: Plotting and the viewer then do without mode names.
UNREADABLE_CONFIGURATION = (ValueError, TypeError, LookupError, AttributeError)


def saved_part(config, key):
    """Return the saved ``"adcs_state_machine"`` or ``"obc"`` as Python-backend objects.

    Plotting and the viewer read mode tables from it whatever backend ran.
    """
    from .configuration import satellite_codec

    satellite = satellite_codec.decode_satellite(config, "Python", partial=True, environment_catalogue=True)
    if key == "adcs_state_machine":
        return satellite.adcs.state_machine
    if key == "obc":
        return satellite.obc
    raise KeyError(key)
