"""Configuration of a run, stored in its result (see :mod:`.run`)."""

from . import codecs, satellite_codec, tree
from .codecs import CodecError, NotStoredError
from .run import ConfigurationWarning, records_configuration

__all__ = ["CodecError", "ConfigurationWarning", "NotStoredError", "codecs", "records_configuration",
           "satellite_codec", "tree"]
