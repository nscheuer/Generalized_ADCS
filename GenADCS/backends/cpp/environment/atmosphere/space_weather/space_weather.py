"""C++ recorded space-weather indices for NRLMSISE-00."""

from pathlib import Path

from ..._environment import SpaceWeather


def _download(
    cls,
    path: str | Path | None = None,
    *,
    allow_download: bool = False,
    refresh: bool = False,
):
    """Load CelesTrak ``SW-All.csv``, downloading it once if needed.

    The file is looked for at ``path`` (or in the GenADCS user cache) and
    downloaded there when missing, after confirmation in a terminal unless
    ``allow_download`` is true. ``refresh`` downloads the current record over
    an existing file. It is then parsed natively.
    """
    from GenADCS.backends.shared.space_weather import space_weather_file

    return cls.from_csv(
        space_weather_file(path, allow_download=allow_download, refresh=refresh)
    )


SpaceWeather.download = classmethod(_download)

__all__ = ["SpaceWeather"]
