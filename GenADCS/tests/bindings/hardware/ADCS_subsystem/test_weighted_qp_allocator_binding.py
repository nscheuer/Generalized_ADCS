"""Python binding behavior for native QPWAllocator/QPGAllocator and allocate_qpw/qpg."""

from importlib import import_module
import math
from typing import Any

import numpy as np
import pytest

from GenADCS.backends.python.hardware import AttitudeController as PyAttitudeController
from GenADCS.backends.python.hardware import MRPFeedbackLinearized as PyMRPFeedback
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import (
    QPGAllocator as PyQPGAllocator,
    QPWAllocator as PyQPWAllocator,
)
from GenADCS.backends.shared.validation import _validate_native_controller


def _alloc_mod(name: str) -> Any:
    return import_module(
        f"GenADCS.backends.{name}.hardware.ADCS_subsystem.controllers.allocator"
    )


def test_qpw_allocator_binding_defaults_getters_and_errors(
    subsystem_backend: Any, subsystem_backend_name: str
) -> None:
    alloc = subsystem_backend.QPWAllocator()
    assert isinstance(alloc, subsystem_backend.Allocator)
    assert alloc.kind == 4
    assert alloc.parallel_weight == 1.0
    assert alloc.perpendicular_weight == 100.0
    custom = _alloc_mod(subsystem_backend_name).QPWAllocator(
        parallel_weight=2.0, perpendicular_weight=50.0
    )
    assert (custom.parallel_weight, custom.perpendicular_weight) == (2.0, 50.0)
    params = custom.to_params()
    assert isinstance(params, np.ndarray) and params.dtype == np.float64
    np.testing.assert_array_equal(params, [25.0])
    np.testing.assert_array_equal(subsystem_backend.QPAllocator().to_params(), [0.0])
    for kwargs in (
        {"parallel_weight": 0.0},
        {"perpendicular_weight": -1.0},
        {"parallel_weight": math.nan},
    ):
        with pytest.raises(ValueError):
            subsystem_backend.QPWAllocator(**kwargs)


def test_qpg_allocator_binding_getters_and_errors(subsystem_backend: Any) -> None:
    alloc = subsystem_backend.QPGAllocator(gamma=0.1)
    assert isinstance(alloc, subsystem_backend.Allocator)
    assert alloc.kind == 5
    assert alloc.gamma == 0.1
    np.testing.assert_array_equal(alloc.to_params(), [0.1])
    with pytest.raises(TypeError):
        subsystem_backend.QPGAllocator()
    with pytest.raises(ValueError):
        subsystem_backend.QPGAllocator(math.inf)


def test_weighted_allocate_functions_binding_types_and_shapes(
    subsystem_backend_name: str,
) -> None:
    mod = _alloc_mod(subsystem_backend_name)
    a_rw = np.array([[0.0], [0.0], [1.0]])
    a_mtq = np.eye(3)
    b_body = np.array([0.0, 0.0, 4e-5])
    tau = [2e-5, -1e-5, 0.02]
    for u_rw, u_mtq in (
        mod.allocate_qpw(tau, a_rw, a_mtq, b_body, [0.05], [2.0, 2.0, 2.0], 1.0, 100.0),
        mod.allocate_qpg(
            tau, a_rw, a_mtq, b_body, [0.05], [2.0, 2.0, 2.0], [0.0, 0.0, 0.1], 0.1
        ),
    ):
        assert isinstance(u_rw, np.ndarray) and isinstance(u_mtq, np.ndarray)
        assert u_rw.shape == (1,) and u_mtq.shape == (3,)
        assert u_rw.dtype == np.float64 and u_mtq.dtype == np.float64


def test_attitude_controller_carries_allocator_parameter(subsystem_backend: Any) -> None:
    fb = subsystem_backend.MRPFeedbackLinearized(kp=np.eye(3), kd=np.eye(3))
    for alloc, kind, param in (
        (subsystem_backend.QPWAllocator(2.0, 50.0), 4.0, 25.0),
        (subsystem_backend.QPGAllocator(0.3), 5.0, 0.3),
        (subsystem_backend.QPAllocator(), 3.0, 0.0),
    ):
        p = subsystem_backend.AttitudeController(feedback=fb, allocator=alloc).to_params()
        assert p.shape == (8,)
        assert p[2] == kind
        assert p[7] == param


@pytest.mark.parametrize("backend", ["C", "Rust"])
def test_python_weighted_allocators_pass_native_validation(backend: str) -> None:
    fb = PyMRPFeedback(kp=np.eye(3), kd=np.eye(3))
    for alloc in (PyQPWAllocator(), PyQPGAllocator(0.1)):
        _validate_native_controller(PyAttitudeController(feedback=fb, allocator=alloc), backend)
