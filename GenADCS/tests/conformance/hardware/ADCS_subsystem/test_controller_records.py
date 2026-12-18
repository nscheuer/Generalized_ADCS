"""A single setup contract for Python tables and the two native adapters."""

from importlib import import_module

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem import controllers as laws
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.runtime import ControllerTable
from GenADCS.backends.shared.controller_records import WheelControl, lower_controller


@pytest.mark.parametrize("source", ("python", "cpp", "rust"))
def test_records_from_each_api(source: str) -> None:
    api = import_module(f"GenADCS.backends.{source}.hardware.ADCS_subsystem.controllers")
    kp = ((2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 2.0))
    kd = ((0.0, 0.0, 0.0),) * 3
    controller = api.AttitudeController(
        api.QuaternionPD(2.0, 0.0),
        api.Passthrough(),
        api.LPAllocator(),
        api.HoganSchaubManagement(0.1, [0.2, -0.1], 0.3),
    )
    for instance, expected in (
        (api.NoController(), ("NoController",)),
        (api.BDot(1.5), ("BDot", 1.5)),
        (api.BCross(2.5), ("BCross", 2.5)),
        (api.Lovera(2.0, 0.0, 0.1), ("Lovera", kp, kd, 0.1, False)),
        (api.Lovera(2.0, 0.0, 0.1, True), ("Lovera", kp, kd, 0.1, True)),
        (api.Wisniewski(2.0, 0.0), ("Wisniewski", kp, kd, False)),
        (api.Wisniewski(2.0, 0.0, True), ("Wisniewski", kp, kd, True)),
        (api.WisniewskiPD(2.0, 0.0), ("WisniewskiPD", kp, kd, None, False)),
        (api.WisniewskiPD(2.0, 0.0, True), ("WisniewskiPD", kp, kd, None, True)),
        (api.MagSpin(), ("MagSpin", (0.0, 0.0, 1.0), 7e-4, 0.26, 0.15, 1e5, None)),
        (
            controller,
            (
                "AttitudeController",
                "QuaternionPD",
                "Passthrough",
                "LPAllocator",
                "HoganSchaubManagement",
                kp,
                kd,
                0.1,
                (0.2, -0.1),
                0.3,
            ),
        ),
    ):
        assert lower_controller(instance, "C") == expected
        assert lower_controller(instance, "Rust") == expected


@pytest.mark.parametrize("stage", ("feedback", "feedforward", "allocator", "desaturation"))
@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_direct_setup_rejects_lost_stages(stage: str, backend: str) -> None:
    ctrl = laws.AttitudeController(laws.QuaternionPD(2.0, 0.0))
    name = type(getattr(ctrl, stage)).__name__
    setattr(ctrl, stage, type(name, (), {})())
    with pytest.raises(NotImplementedError, match=f"{stage.capitalize()} '{name}'"):
        if backend == "Python":
            ControllerTable().register(ctrl)
        else:
            lower_controller(ctrl, backend)


@pytest.mark.parametrize("backend", ("C", "Rust"))
def test_renamed_controller_cannot_select_a_builtin(backend: str) -> None:
    lookalike = type("BDot", (), {"gain": 0.25})()
    with pytest.raises(NotImplementedError, match="Controller 'BDot'"):
        lower_controller(lookalike, backend)


def test_controller_table_snapshots_the_current_spin_axis() -> None:
    spin = laws.MagSpin()
    spin.axis = np.array([2.0, 0.0, 0.0])
    table = ControllerTable()
    index = table.register(spin)
    spin.axis[:] = 0.0
    np.testing.assert_array_equal(table.params[index][:3], [1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="axis"):
        table.register(spin)


def test_table_keeps_its_own_gains_and_wheel_targets() -> None:
    feedback = laws.QuaternionPD(2.0, 0.0)
    management = laws.HoganSchaubManagement(0.1, np.array([0.2, -0.1]), 0.3)
    ctrl = laws.AttitudeController(feedback, desaturation=management)
    table = ControllerTable()
    index = table.register(ctrl)
    feedback.kp[0, 0] = 5.0
    management.target_momentum = 0.4
    np.testing.assert_array_equal(table.kp[index], np.eye(3) * 2.0)
    saved = table.objects[index]
    assert isinstance(saved, laws.AttitudeController)
    np.testing.assert_array_equal(saved.desaturation.target_vector(2), [0.2, -0.1])


@pytest.mark.parametrize("law", (laws.QuaternionPD, laws.MRPFeedbackLinearized))
@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_setup_rechecks_edited_gains(backend: str, law: type) -> None:
    feedback = law(2.0, 0.0)
    ctrl = laws.AttitudeController(feedback)
    feedback.kp[0, 1] = -0.25
    expected = [[2, -0.25, 0], [0, 2, 0], [0, 0, 2]]

    if backend == "Python":
        table = ControllerTable()
        index = table.register(ctrl)
        np.testing.assert_array_equal(table.kp[index], expected)
    else:
        record = lower_controller(ctrl, backend)
        assert isinstance(record, WheelControl)
        np.testing.assert_array_equal(record.kp, expected)

    feedback.kd[2, 0] = np.nan
    with pytest.raises(ValueError, match="kd must be finite"):
        if backend == "Python":
            ControllerTable().register(ctrl)
        else:
            lower_controller(ctrl, backend)
