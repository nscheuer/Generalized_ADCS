"""Locate large data assets and request consent before downloading them."""

from __future__ import annotations

import os
import sys
import hashlib
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

from tqdm.auto import tqdm


def user_viewer_dir() -> Path:
    """Writable per-user persistent viewer root on Linux, macOS, and Windows.

    - macOS: ``~/Library/Application Support/genADCS/viewer/``
    - Linux: ``~/.local/share/genADCS/viewer/`` (or ``$XDG_DATA_HOME/genADCS/viewer/``)
    - Windows: ``%LOCALAPPDATA%\\genADCS\\viewer\\``

    ``GENADCS_VIEWER_DIR`` takes precedence on every platform.
    """
    override = os.environ.get("GENADCS_VIEWER_DIR")
    if override:
        return Path(override).expanduser()
    platform = getattr(sys, "platform", "linux")
    if platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        xdg = os.environ.get("XDG_DATA_HOME")
        base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return base / "genADCS" / "viewer"


def user_cache_dir() -> Path:
    """Alias for :func:`user_viewer_dir`."""
    return user_viewer_dir()


@dataclass(frozen=True)
class Asset:
    name: str
    url: str
    filename: str
    sha256: str | None = None


KERNEL_DIR = Path(__file__).resolve().parents[1] / "environment" / "kernels"
NAIF = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/"
ASSETS = {
    name: Asset(name, NAIF + name + ".bsp", name + ".bsp")
    for name in ("de421", "de442", "de442s", "de441_part-1", "de441_part-2")
}
ASSETS.update({
    "bsc5": Asset("bsc5", "https://cdsarc.cds.unistra.fr/ftp/cats/V/50/catalog.gz", "bsc5_catalog.gz"),
    "hipparcos": Asset("hipparcos", "https://cdsarc.cds.unistra.fr/ftp/cats/I/239/hip_main.dat", "hip_main.dat"),
    # The SHC-format file from the official IGRF-14 release, version 2 of 2024-11-25
    # (doi:10.5281/zenodo.14218973; all versions: doi:10.5281/zenodo.14012302). This is the
    # file bundled as the IGRF14 kernel; version 1 (record 14012303) holds a different file.
    # NOAA's igrf14coeffs.txt is a wide table in a different format that _read_shc cannot parse.
    "igrf14": Asset(
        "igrf14", "https://zenodo.org/records/14218973/files/IGRF14.shc?download=1", "IGRF14.shc",
        sha256="717f6dce821a8f2bfcc6a77f79cc227ba91f61aeb458d5433e8c72450d48f8e0",
    ),
    "wmm2025": Asset("wmm2025", "https://www.ngdc.noaa.gov/geomag/calculators/mobileStatic/WMM.COF", "WMM2025.COF"),
})
ASSETS.update({
    "chaos8_core": Asset("CHAOS8 core", "https://zenodo.org/records/22959079/files/CHAOS-8.7_core.shc?download=1", "CHAOS-8.7_core.shc"),
    "chaos8_static": Asset("CHAOS8 static", "https://zenodo.org/records/22959079/files/CHAOS-8.7_static.shc?download=1", "CHAOS-8.7_static.shc"),
})


class AssetManager:
    """Resolve registered files from local directories or a user cache."""

    def __init__(self, registry=None, locations=None, cache_dir=None):
        self.registry = ASSETS if registry is None else registry
        self.locations = [KERNEL_DIR] if locations is None else [Path(p) for p in locations]
        self.cache_dir = Path(cache_dir) if cache_dir is not None else user_cache_dir()

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def get(self, name: str, *, destination=None, interactive=True, allow_download=False) -> Path:
        asset = self.registry[name]
        candidates = ([Path(destination)] if destination is not None else
                      [p / asset.filename for p in self.locations] + [self.cache_dir / asset.filename])
        for path in candidates:
            if path.is_file():
                if asset.sha256 and self._sha256(path) != asset.sha256:
                    raise ValueError(f"Checksum mismatch for {name}: {path}")
                return path
        target = Path(destination) if destination is not None else self.cache_dir / asset.filename
        if not allow_download:
            if not interactive or not sys.stdin.isatty():
                raise FileNotFoundError(
                    f"Missing {name}: {target}. Run this in a terminal and approve the download, "
                    "or place the asset at that path."
                )
            answer = input(f"Download {name} from {asset.url} to {target}? [y/N] ")
            if answer.strip().lower() not in ("y", "yes"):
                raise FileNotFoundError(f"Download declined for {name}: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        try:
            request = Request(
                asset.url,
                headers={"User-Agent": "Generalized-ADCS/0.2 (+https://github.com/nscheuer/Generalized_ADCS)"},
            )
            print(f"Downloading {name} from {asset.url}...", flush=True)
            with tqdm(unit="B", unit_scale=True, unit_divisor=1024, desc=name) as bar:
                bar.set_postfix_str("connecting")
                bar.refresh()
                with urlopen(request, timeout=30) as response, partial.open("wb") as output:
                    bar.set_postfix_str("")
                    length = response.headers.get("Content-Length")
                    if length is not None:
                        bar.total = int(length)
                        bar.refresh()
                    while chunk := response.read(64 * 1024):
                        output.write(chunk)
                        bar.update(len(chunk))
            if asset.sha256:
                if self._sha256(partial) != asset.sha256:
                    raise ValueError(f"Checksum mismatch for {name}")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
        return target
