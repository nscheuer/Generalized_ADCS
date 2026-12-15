"""Exercise setup selection in an isolated directory without installing packages."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which("bash") and os.name == "posix", "POSIX setup script")
class TestSetup(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bash = shutil.which("bash")
        self.script = Path(__file__).with_name("setup.sh").resolve()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        (self.bin / "mkdir").symlink_to(shutil.which("mkdir"))
        self.stub("git", "pwd")
        self.stub("python3", "exit 1")
        for key in ("genadcs3", "adcs2", "basilisk", "orekit"):
            folder = self.root / ".bench" / key / "bin"
            folder.mkdir(parents=True)
            self.stub("python", "exit 1", folder)
            self.stub("pip", f'echo {key} "$@"', folder)
            (folder / "activate").write_text(
                'export PATH="$PWD/.bench/genadcs3/bin:$PATH"\n'
            )

    def stub(self, name, body, folder=None):
        path = (folder or self.bin) / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)

    def setup_tools(self, *tools, status=0):
        result = subprocess.run(
            [self.bash, str(self.script), *tools],
            cwd=self.root,
            env={"PATH": str(self.bin)},
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, status, result.stderr)
        return result.stdout + result.stderr

    def test_external_tools_need_no_native_toolchain(self):
        log = self.setup_tools("orekit", "basilisk")
        self.assertIn("orekit-jpype==", log)
        self.assertIn("bsk==", log)
        self.assertNotIn("generalized-adcs==", log)

    def test_only_cpp_finds_environment_cmake(self):
        for name in ("just", "ninja", "sccache"):
            self.stub(name, 'echo "$@"')
        self.stub("cmake", "exit 0", self.root / ".bench" / "genadcs3" / "bin")
        log = self.setup_tools("genadcs3-cpp")
        self.assertIn("build.cpp.just", log)
        self.assertNotIn("build.rust.just", log)

    def test_rust_needs_cargo_but_no_cpp_tools(self):
        self.stub("just", 'echo "$@"')
        self.stub("sccache", "exit 0")
        self.assertIn("missing: cargo", self.setup_tools("genadcs3-rust", status=1))
        self.stub("cargo", "exit 0")
        log = self.setup_tools("genadcs3-rust")
        self.assertIn("build.rust.just", log)
        self.assertNotIn("build.cpp.just", log)

    def test_default_still_builds_every_tool_once(self):
        for name in ("just", "ninja", "sccache", "cmake", "cargo"):
            self.stub(name, 'echo "$@"')
        log = self.setup_tools()
        for key in (
            "build.python.just",
            "build.cpp.just",
            "build.rust.just",
            "generalized-adcs==",
            "bsk==",
            "orekit-jpype==",
        ):
            self.assertEqual(log.count(key), 1)

    def test_python_only_and_unknown_tool(self):
        self.stub("just", 'echo "$@"')
        log = self.setup_tools("genadcs3-python", "genadcs3-python")
        self.assertEqual(log.count("build.python.just"), 1)
        self.assertNotIn("build.cpp.just", log)
        self.assertNotIn("build.rust.just", log)
        self.assertIn("unknown benchmark tool", self.setup_tools("invalid", status=2))
