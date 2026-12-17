"""Catch release version drift before building the Rust extensions (Python 3.11+)."""

from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[2]
RUST = ROOT / "GenADCS/backends/rust"


def read(path: Path) -> dict:
    with path.open("rb") as stream:
        return tomllib.load(stream)


def main() -> None:
    version = read(ROOT / "pyproject.toml")["project"]["version"]
    workspace = read(RUST / "Cargo.toml")["workspace"]
    if workspace["package"]["version"] != version:
        raise SystemExit(f"Set the Rust workspace version to {version} and refresh Cargo.lock")

    # The root simulation crate is itself a package alongside the listed members.
    for directory in [".", *workspace["members"]]:
        crate = RUST / directory
        package = read(crate / "Cargo.toml")["package"]
        if package["version"] != {"workspace": True}:
            raise SystemExit(f"{crate}/Cargo.toml must inherit version.workspace")
        if crate != RUST and (crate / "Cargo.lock").exists():
            raise SystemExit(f"{crate}/Cargo.lock is unused. Commit only the workspace lock")
        if (crate / "pyproject.toml").exists():
            project = read(crate / "pyproject.toml")["project"]
            if project["name"] != package["name"] or "version" not in project.get("dynamic", []):
                raise SystemExit(f"{crate}/pyproject.toml must follow the crate name and version")
    print(f"Python and {1 + len(workspace['members'])} Rust packages use {version}")


if __name__ == "__main__":
    main()
