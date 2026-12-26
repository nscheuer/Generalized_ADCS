"""Offline comparison of the final distribution set with the release checkout.

Requires Python 3.11+ and packaging. This does not import or extract archives.
Use the smoke job on each platform to test the native binaries themselves.
"""

import argparse
import hashlib
import re
import tarfile
import zipfile
from collections import Counter
from email.parser import BytesParser
from pathlib import Path

import tomllib
from packaging.tags import parse_tag
from packaging.utils import canonicalize_name, parse_sdist_filename, parse_wheel_filename
from packaging.version import Version

# Match ci-distributions.yml. Multiple manylinux compatibility tags
# on one repaired wheel count as a single platform.
TARGETS = {
    "Linux x86-64": r"manylinux(?:_\d+_\d+|1|2010|2014)_x86_64",
    "Windows x86-64": r"win_amd64",
    "macOS arm64": r"macosx_\d+_\d+_arm64",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_metadata(raw, project):
    info = BytesParser().parsebytes(raw)
    for field, expected in (
        ("Name", project["name"]),
        ("Version", project["version"]),
        ("Requires-Python", project["requires-python"]),
        ("License-Expression", project["license"]),
    ):
        require(info.get_all(field) == [expected], f"{field} differs from pyproject.toml")
    return sorted(info.get_all("Requires-Dist", []))


LEAP_TABLE = "GenADCS/backends/shared/leap_seconds.inc"


def payload(name):
    return name.startswith("GenADCS/") and (
        name.endswith(".py")
        or name == LEAP_TABLE
        or name.startswith(("GenADCS/kernels/", "GenADCS/backends/shared/viewer/"))
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def expected_extensions(files, read):
    # The native jobs exercise importability. Check that the gathered wheels
    # actually contain the target names declared by this source archive.
    cpp = read("GenADCS/backends/cpp/CMakeLists.txt").decode()
    targets = re.findall(r"(?m)^\s*pybind11_add_module\(\s*(\w+)", cpp)
    rust = []
    for name in files:
        if name.startswith("GenADCS/backends/rust/") and name.endswith("/Cargo.toml"):
            library = tomllib.loads(read(name).decode()).get("lib", {})
            if "cdylib" in library.get("crate-type", []):
                rust.append(library["name"])
    require(targets and rust, "Missing native extension declarations in source")
    return {"cpp": sorted(targets), "rust": sorted(rust)}


def read_source(path, project):
    prefix = path.name.removesuffix(".tar.gz") + "/"
    with tarfile.open(path, "r:gz") as archive:
        files = {}
        for item in archive:
            if item.isdir():
                continue
            require(item.isfile() and item.name.startswith(prefix), f"Unexpected {item.name}")
            key = item.name[len(prefix) :]
            require(key not in files, f"Duplicate source member {key}")
            files[key] = item

        def read(name):
            return archive.extractfile(files[name]).read()

        source = tomllib.loads(read("pyproject.toml").decode())["project"]
        require(source == project, "Archived project metadata differs from checkout")
        deps = read_metadata(read("PKG-INFO"), project)
        require("GenADCS/__init__.py" in files, "Missing GenADCS package")
        return (
            deps,
            {name: digest(read(name)) for name in files if payload(name)},
            expected_extensions(files, read),
        )


def platform_for(tags, mac_limit):
    platforms = set()
    for tag in tags:
        require((tag.interpreter, tag.abi) == ("cp315", "cp315"), f"Unexpected ABI {tag}")
        system = next((k for k, pat in TARGETS.items() if re.fullmatch(pat, tag.platform)), None)
        require(system, f"Unexpected platform {tag.platform}")
        if system == "macOS arm64":
            minimum = tuple(map(int, tag.platform.split("_")[1:3]))
            require(minimum <= (mac_limit, 0), f"{tag.platform} excludes macOS {mac_limit}.0")
        platforms.add(system)
    require(len(platforms) == 1, "Expected one target per wheel")
    return platforms.pop()


def windows_init(data, metadata):
    """Remove only the known DLL lookup inserted by the Windows repair tool."""
    match = re.match(rb"Version: (\d+\.\d+\.\d+)\r?\n", metadata)
    require(match, "Unknown delvewheel metadata")
    function = "_delvewheel_patch_" + match[1].decode().replace(".", "_")
    patch = f"""

# start delvewheel patch
def {function}():
    import os
    if os.path.isdir(libs_dir := os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, 'genadcs.libs'))):
        os.add_dll_directory(libs_dir)


{function}()
del {function}
# end delvewheel patch

""".encode()
    require(data.count(patch) == 1, "Unexpected Windows DLL bootstrap")
    return data.replace(patch, b"", 1)


def check_wheel(path, project, tags, source):
    deps, expected, modules = source
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "Duplicate wheel members")
        (meta,) = [n for n in names if n.endswith(".dist-info/METADATA")]
        prefix = meta.removesuffix("METADATA")
        require(
            prefix == path.name.split("-", 2)[0] + "-" + project["version"] + ".dist-info/",
            "Wrong dist-info directory",
        )
        wheel = BytesParser().parsebytes(archive.read(prefix + "WHEEL"))
        require(wheel["Root-Is-Purelib"] == "false", "Expected native wheel")
        require(prefix + "RECORD" in names, "Missing wheel RECORD")
        internal = set().union(*(parse_tag(t) for t in wheel.get_all("Tag", [])))
        require(internal == tags, "WHEEL tags and filename disagree")
        require(read_metadata(archive.read(meta), project) == deps, "Dependency drift")
        for backend, expected_modules in modules.items():
            paths = [
                n
                for n in names
                if n.startswith(f"GenADCS/backends/{backend}/") and n.endswith((".so", ".pyd"))
            ]
            actual_modules = sorted(Path(n).name.split(".")[0] for n in paths)
            require(
                actual_modules == expected_modules,
                f"{backend} extensions differ from source targets",
            )
            platform = next(iter(tags)).platform
            if platform == "win_amd64":
                suffix = ".cp315-win_amd64.pyd"
            elif platform.startswith("macosx_"):
                suffix = ".cpython-315-darwin.so"
            else:
                suffix = ".cpython-315-x86_64-linux-gnu.so"
            require(all(n.endswith(suffix) for n in paths), f"{backend} extension ABI mismatch")
            require(all(archive.getinfo(n).file_size for n in paths), f"Empty {backend} extension")
        actual = {}
        for name in names:
            if not payload(name) or name.endswith("/"):
                continue
            data = archive.read(name)
            if (
                platform == "win_amd64"
                and name == "GenADCS/__init__.py"
                and prefix + "DELVEWHEEL" in names
            ):
                data = windows_init(data, archive.read(prefix + "DELVEWHEEL"))
            actual[name] = digest(data)
        drift = sorted(
            k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k)
        )
        require(not drift, f"Source payload drift in {len(drift)} files, starting with {drift[:3]}")
    return len(actual)


def audit(directory, metadata):
    project = tomllib.loads(metadata.read_text(encoding="utf8"))["project"]
    identity = canonicalize_name(project["name"]), Version(project["version"])
    # Keep downloads separate so a duplicate filename cannot hide another wheel.
    bundles = sorted(directory.iterdir())
    require(len(bundles) == len(TARGETS) + 1, "Expected one artifact per build")
    artifacts = []
    for bundle in bundles:
        require(bundle.is_dir() and bundle.name.startswith("dist-"), f"Unexpected {bundle}")
        files = list(bundle.iterdir())
        require(len(files) == 1 and files[0].is_file(), f"Expected one file in {bundle}")
        artifacts.append(files[0])
    archives = [f for f in artifacts if f.name.endswith(".tar.gz")]
    wheels = [f for f in artifacts if f.suffix == ".whl"]
    require(len(archives) == 1, "Expected exactly one source archive")
    require(len(artifacts) == len(wheels) + 1, "Unexpected files in distribution directory")
    require(parse_sdist_filename(archives[0].name) == identity, "Wrong sdist name or version")
    source = read_source(archives[0], project)
    # Python reads this file at import. Native builds embed the same data.
    # Checking the wheels against the sdist alone misses a broken sdist.
    table = metadata.parent / LEAP_TABLE
    if table.is_file() or LEAP_TABLE in source[1]:
        require(
            table.is_file() and source[1].get(LEAP_TABLE) == digest(table.read_bytes()),
            f"Source archive differs from checkout for {LEAP_TABLE}",
        )
    expected = list(TARGETS)
    found = []
    errors = []
    for path in wheels:
        try:
            name, version, build, tags = parse_wheel_filename(path.name)
            require(
                (name, version) == identity and not build, "Unexpected wheel name/version/build"
            )
            count = check_wheel(path, project, tags, source)
            print(f"{path.name} matches the sdist metadata and {count} source/data files")
            found.append(platform_for(tags, 14))
        except (KeyError, ValueError, zipfile.BadZipFile) as exc:
            errors.append(f"{path.name} — {exc}")
    if Counter(found) != Counter(expected):
        errors.append(f"Expected one each of {expected}, accepted {found}")
    require(not errors, "\n".join(errors))
    print("Distribution set passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--metadata", type=Path, default=Path("pyproject.toml"))
    args = parser.parse_args()
    try:
        audit(args.directory, args.metadata)
    except (KeyError, ValueError, OSError, tarfile.TarError) as exc:
        raise SystemExit(str(exc)) from exc
