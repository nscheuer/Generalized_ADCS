"""Environment composition container used by the force and torque models."""


class Environment:
    def __init__(self, planetary_body=None, atmosphere=None, magnetic_field=None, j_gravity=None, ephemeris=None):
        if planetary_body is None:
            from .planetary_body import Earth
            planetary_body = Earth()
        self.planetary_body = planetary_body
        self.atmosphere = atmosphere
        self.magnetic_field = magnetic_field
        self.j_gravity = j_gravity
        self.ephemeris = ephemeris

    def to_json(self):
        """Return the models and their settings as versioned JSON (see the Python backend)."""
        from GenADCS.backends.shared.runconfig import environment_to_json

        return environment_to_json(self)

    @classmethod
    def from_json(cls, text, allow_custom=False):
        """Rebuild an environment from ``to_json`` text written on any backend."""
        from GenADCS.backends.shared.runconfig import environment_from_json

        return environment_from_json(text, "Rust", allow_custom)


__all__ = ["Environment"]
