"""Generated native tabs must point to classes and functions their modules expose."""

from pathlib import Path

import pytest

from docs import generate_python_api as generator
from GenADCS.backends.python.hardware.ADCS_subsystem import goals


def test_public_goals_have_native_reference_tabs(tmp_path: Path) -> None:
    for name in goals.__all__:
        if not name.endswith("Goal"):
            continue
        module = getattr(goals, name).__module__
        relative = Path(*module.split(".")[3:]).with_suffix(".py")
        generator.write_module_page(generator.SOURCE / relative, tmp_path)
        page = (tmp_path / relative.with_suffix(".md")).read_text(encoding="utf-8")
        for backend in ("python", "cpp", "rust"):
            assert page.count(f":sync: {backend}\n") == 1, (name, backend)
        for backend in ("cpp", "rust"):
            assert f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.goals.{name}" in page


def test_absent_export_does_not_get_a_native_tab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(generator, "ROOT", tmp_path)
    source = tmp_path / "local_goal.py"
    source.write_text("class LocalGoal:\n    pass\n", encoding="utf-8")
    native = tmp_path / "rust"
    native.mkdir()
    (native / "__init__.py").write_text("from ._native import OtherGoal\n", encoding="utf-8")
    assert generator.native_class_docs(source, native / source.name) == ""


def test_wrapper_documents_public_classes_without_internal_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(generator, "ROOT", tmp_path)
    source = tmp_path / "sensor.py"
    source.write_text("class Sensor:\n    pass\nclass Internal:\n    pass\n", encoding="utf-8")
    wrapper = tmp_path / "cpp" / "sensor.py"
    wrapper.parent.mkdir()
    wrapper.write_text(
        "from ._native import Sensor, Internal\n__all__ = ['Sensor']\n", encoding="utf-8"
    )
    reference = generator.native_wrapper_docs(source, wrapper, "")
    assert ".. autoclass:: cpp.sensor.Sensor\n" in reference
    assert "Internal" not in reference


def test_registered_devices_and_filters_have_usable_tabs(tmp_path: Path) -> None:
    from GenADCS.backends.python.hardware.ADCS_subsystem import (
        actuators,
        controllers,
        estimator,
        sensors,
    )
    from GenADCS.backends.shared import goal_records, sensor_records

    python_only = {"ControllerInput", "CustomController", "PointingKind", "PointingReference"}
    interfaces = {"Controller", "Feedforward", "Feedback", "Allocator", "Desaturation"}
    classes = {
        actuators: [
            name
            for name, obj in vars(actuators).items()
            if isinstance(obj, type) and obj.__module__.startswith(actuators.__name__ + ".")
        ],
        controllers: [name for name in controllers.__all__ if name not in python_only | interfaces],
        estimator: [
            name
            for name in estimator.__all__
            if name.startswith(("Attitude", "Augmented", "Orbit"))
            and not name.endswith(("Estimator", "Estimate"))
        ],
        goals: [spec.name for spec in goal_records.SPECS.values()],
        sensors: [spec.name for spec in sensor_records.SPECS.values()],
    }
    output = generator.ROOT / "docs" / "source" / "backends" / "python_reference"
    for package, names in classes.items():
        for name in names:
            cls = getattr(package, name)
            relative = Path(*cls.__module__.split(".")[3:]).with_suffix(".py")
            source = generator.SOURCE / relative
            topic = generator.topic_for(source, output)
            if topic.stem == source.stem:
                page = topic.read_text(encoding="utf-8")
            else:
                generator.write_module_page(source, tmp_path)
                page = (tmp_path / relative.with_suffix(".md")).read_text(encoding="utf-8")
            for backend in generator.BACKENDS:
                marker = f":sync: {backend}\n"
                assert page.count(marker) == 1, (name, backend)
                tab = page.split(marker)[1].split(":::{tab-item}")[0]
                if backend == "python":
                    continue
                wrapper = generator.ROOT / "GenADCS" / "backends" / backend / relative
                if topic.stem == source.stem:
                    assert name in tab, (name, backend)
                elif not wrapper.exists() or name in generator.package_exports(wrapper):
                    assert f".{name}\n" in tab, (name, backend)


@pytest.mark.parametrize(
    ("relative", "name"),
    [
        ("helpers/math/rotations/dcm/dcm", "DCM"),
        (
            "helpers/math/rotations/mrp/modified_rodrigues_parameters",
            "Modified_Rodriguez_Parameters",
        ),
        ("helpers/math/rotations/quaternion/quaternion", "Quaternion"),
        ("helpers/math/rotations/rodrigues/rodrigues_parameters", "Rodriguez_Parameters"),
        ("environment/ephemeris/ephemeris_model", "EphemerisModel"),
    ],
)
def test_imports_and_aliases_are_documented(tmp_path: Path, relative: str, name: str) -> None:
    generator.write_module_page(generator.SOURCE / f"{relative}.py", tmp_path)
    page = (tmp_path / f"{relative}.md").read_text(encoding="utf-8")
    for backend in ("cpp", "rust"):
        module = ".".join(("GenADCS", "backends", backend, *Path(relative).parts))
        assert page.count(f".. autoclass:: {module}.{name}\n") == 1


@pytest.mark.parametrize(
    ("relative", "name"),
    [
        ("frames/conversions", "convert_vector"),
        ("time/conversions", "calendar_to_jd"),
        ("rotations/dcm/kernels", "compose_dcm"),
        ("rotations/quaternion/interpolation", "slerp"),
    ],
)
def test_function_wrappers_exclude_python_only_members(
    tmp_path: Path, relative: str, name: str
) -> None:
    path = Path("helpers/math") / relative
    generator.write_module_page(generator.SOURCE / path.with_suffix(".py"), tmp_path)
    page = (tmp_path / path.with_suffix(".md")).read_text(encoding="utf-8")
    for backend in ("cpp", "rust"):
        module = ".".join(("GenADCS", "backends", backend, *path.parts))
        assert page.count(f".. autofunction:: {module}.{name}\n") == 1
    assert ".FrameContext" not in page
    assert ".quaternion_mean" not in page


def test_private_only_wrapper_has_no_empty_native_tab(tmp_path: Path) -> None:
    path = Path("helpers/math/rotations/quaternion/algebra.py")
    generator.write_module_page(generator.SOURCE / path, tmp_path)
    page = (tmp_path / path.with_suffix(".md")).read_text(encoding="utf-8")
    assert ":sync: python" in page
    assert ":sync: cpp" not in page
    assert ":sync: rust" not in page
