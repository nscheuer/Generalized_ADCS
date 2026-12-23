"""Build the two native backends for a standard (non-editable) installation."""

import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from importlib import metadata
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_ext import build_ext

BACKENDS = Path(__file__).resolve().parent / "GenADCS" / "backends"
EXT_SUFFIX = sysconfig.get_config_var("EXT_SUFFIX")


def build_cpp(work, output, notices, env):
    # Use the checksum-pinned Eigen source in CMakeLists.txt and include
    # the notices from the exact headers used for this binary.
    eigen = Path(env.get("GENADCS_EIGEN_SOURCE_DIR", work / "cpp/_deps/eigen-src"))
    options = [
        "-DBUILD_TESTING=OFF",
        # Keep -Werror / /WX in the separate developer and CI builds.
        # Toolchains used by pip include GCC 14, which diagnoses Eigen's
        # dynamic isApprox reduction as maybe-uninitialized at -O3.
        "-DGENADCS_STRICT_WARNINGS=OFF",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF",
        "-DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=ON",
        f"-DPython_EXECUTABLE={sys.executable}",
        f"-DGENADCS_EXTENSION_OUTPUT_ROOT={output}",
    ]
    if "GENADCS_EIGEN_SOURCE_DIR" in env:
        options.append(f"-DFETCHCONTENT_SOURCE_DIR_EIGEN={eigen.resolve()}")
    if sys.platform == "darwin":
        options.append(
            "-DCMAKE_OSX_DEPLOYMENT_TARGET=" + env["MACOSX_DEPLOYMENT_TARGET"]
        )
    build = work / "cpp"
    subprocess.run(
        ["cmake", "-S", BACKENDS / "cpp", "-B", build, "-G", "Ninja", *options],
        env=env,
        check=True,
    )
    subprocess.run(["cmake", "--build", build], env=env, check=True)
    for name in ("MPL2", "BSD", "MINPACK", "README"):
        shutil.copyfile(eigen / f"COPYING.{name}", notices / f"Eigen-{name}.txt")
    dist = metadata.distribution("pybind11")
    license_file = next(f for f in dist.files if f.name == "LICENSE")
    shutil.copyfile(dist.locate_file(license_file), notices / "pybind11.txt")


def build_rust(work, output, notices, env):
    root = BACKENDS / "rust"
    env = dict(env, PYO3_PYTHON=sys.executable)
    if sys.platform == "darwin":
        # Resolve Python symbols in the interpreter that loads each extension.
        key = (
            "CARGO_ENCODED_RUSTFLAGS"
            if "CARGO_ENCODED_RUSTFLAGS" in env
            else "RUSTFLAGS"
        )
        separator = "\x1f" if key == "CARGO_ENCODED_RUSTFLAGS" else " "
        flags = [env.get(key), "-C", "link-arg=-Wl,-undefined,dynamic_lookup"]
        env[key] = separator.join(filter(None, flags))
    result = subprocess.run(
        [
            "cargo",
            "build",
            "--workspace",
            "--release",
            "--locked",
            "--features",
            "python-extension",
            "--target-dir",
            work / "rust",
            "--message-format=json-render-diagnostics",
        ],
        cwd=root,
        env=env,
        check=True,
        stdout=subprocess.PIPE,
    )
    # Cargo names the exact files it produced, including the manifest for
    # each cdylib. Its location mirrors the Python package hierarchy.
    for item in map(json.loads, result.stdout.splitlines()):
        if item["reason"] != "compiler-artifact":
            continue
        crate = Path(item["manifest_path"]).parent.resolve()
        if not crate.is_relative_to(root):
            for path in crate.iterdir():
                if (
                    path.name.lower().startswith(("license", "notice"))
                    and path.is_file()
                ):
                    shutil.copyfile(path, notices / f"{crate.name}-{path.name}")
            continue
        if "cdylib" in item["target"]["kind"]:
            (library,) = (
                Path(p)
                for p in item["filenames"]
                if Path(p).suffix in {".so", ".dll", ".dylib"}
            )
            package = output / crate.relative_to(root)
            package.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(library, package / (item["target"]["name"] + EXT_SUFFIX))


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        # The modules are built by CMake and Cargo instead of setuptools.
        return True


class NativeBuild(build_ext):
    def run(self):
        if self.editable_mode:
            # Developers can still use just the Python backend and rebuild
            # individual backends in place with the existing just recipes.
            return
        if sys.implementation.name != "cpython" or not (3, 15) <= sys.version_info < (3, 16):
            raise RuntimeError("GenADCS native builds require CPython 3.15")
        if not shutil.which("cargo"):
            raise RuntimeError("Install Rust and Cargo to build GenADCS from source")
        env = os.environ.copy()
        env.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "2")
        env.setdefault("CARGO_BUILD_JOBS", "2")
        if sys.platform == "darwin":
            env.setdefault("MACOSX_DEPLOYMENT_TARGET", "14.0")

        # Start with empty native outputs. Never glob prebuilt binaries in a
        # checkout, which can belong to another Python or another revision.
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary).resolve()
            stage = work / "stage"
            notices = stage / "native_licenses"
            notices.mkdir(parents=True)
            build_cpp(work, stage / "cpp", notices, env)
            build_rust(work, stage / "rust", notices, env)
            for name, count in (("cpp", 17), ("rust", 21)):
                modules = list((stage / name).rglob("*" + EXT_SUFFIX))
                if len(modules) != count:
                    raise RuntimeError(
                        f"Expected {count} {name} modules, found {len(modules)}"
                    )
            shutil.copytree(
                stage, Path(self.build_lib) / "GenADCS/backends", dirs_exist_ok=True
            )


setup(distclass=NativeDistribution, cmdclass={"build_ext": NativeBuild})
