"""Spacecraft model import for the 3-D viewer (glTF preferred, STL accepted).

From the repository root, install trimesh and fast-simplification with
``python -m pip install -e ".[viewer]"``. For usage, run
``python -m GenADCS.backends.shared.viewer.mesh_import --help``.
"""

from .importer import PRESET_ROTATIONS, UNIT_SCALE, ImportResult, import_spacecraft

__all__ = ["PRESET_ROTATIONS", "UNIT_SCALE", "ImportResult", "import_spacecraft"]
