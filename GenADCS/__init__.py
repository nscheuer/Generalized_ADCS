"""Generalized ADCS simulation backends.

The package root keeps the original Python API available for examples and
scripts that import public names directly from ``GenADCS``.
"""
from .backends.python import *
from .backends.python import __all__

import sys as _sys

from .backends.python import satellite_factory as _satellite_factory

# Make ``from GenADCS.satellite_factory[.sensors|.actuators|.satellites] import
# ...`` work as ``from ADCS.satellite_factory import ...`` did in 0.2.2. The
# aliases are the same module objects as the backends.python ones.
_sys.modules.setdefault(__name__ + ".satellite_factory", _satellite_factory)
for _sub in ("actuators", "sensors", "satellites"):
    _sys.modules.setdefault(
        f"{__name__}.satellite_factory.{_sub}",
        _sys.modules[f"{_satellite_factory.__name__}.{_sub}"],
    )
del _sub, _sys, _satellite_factory
