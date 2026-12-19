"""Calls that gave a different result or error on one backend (issue #934).

Each test runs on the Python, C++ and Rust backends and states what the Python
backend does. The native backends must do the same.
"""

import inspect
import re
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import GenADCS
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.magnetic_field_model import magnetic_field_model
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    attitude_mekf,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

KERNELS = Path(GenADCS.__file__).parent / "kernels"
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
PARAMETERS = {
    "mrp": "mrp.modified_rodrigues_parameters:Modified_Rodriguez_Parameters",
    "rodrigues": "rodrigues.rodrigues_parameters:Rodriguez_Parameters",
}
SEQUENTIAL_FILTERS = ("AttitudeSequentialUKF", "AttitudeSequentialSRUKF")
# Where each backend keeps the helpers that its package does not export.
ATMOSPHERIC_DENSITY = "environment.atmosphere.atmospheric_model"
VALIDATE_SEED = {
    "python": "helpers.random.philox",
    "cpp": "hardware.ADCS_subsystem._adcs_subsystem",
    "rust": "helpers.random",
}
RECORDED_ROWS = {
    "python": "simulate",
    "cpp": "propagation._separate",
    "rust": "_simulate",
}


@pytest.fixture(params=("python", "cpp", "rust"), ids=lambda name: name)
def backend(request: pytest.FixtureRequest) -> str:
    name: str = request.param
    try:
        import_module(f"GenADCS.backends.{name}.simulate")
    except ImportError as exc:
        pytest.fail(f"{name} backend is unavailable; build its extensions first: {exc}")
    return name


def _module(backend: str, path: str) -> Any:
    return import_module(f"GenADCS.backends.{backend}.{path}")


def _parameters(backend: str, kind: str) -> Any:
    path, name = PARAMETERS[kind].split(":")
    return getattr(_module(backend, f"helpers.math.rotations.{path}"), name)


# ------------------------------------------------- rotation parameter classes
def test_mrp_normalized_returns_the_primary_set(backend: str) -> None:
    primary = np.array([0.1, -0.2, 0.3])
    shadow = _parameters(backend, "mrp")(primary).switch_shadow_set()
    # The shadow set of a primary set has a norm above one.
    assert shadow.norm > 1.0
    np.testing.assert_allclose(shadow.components, -primary / (primary @ primary), rtol=1e-15)
    restored = shadow.normalized()
    assert restored.norm <= 1.0
    np.testing.assert_allclose(restored.components, primary, rtol=1e-14)
    # A primary set is returned unchanged.
    np.testing.assert_array_equal(restored.normalized().components, restored.components)


@pytest.mark.parametrize("kind", sorted(PARAMETERS))
@pytest.mark.parametrize(
    "matrix",
    [
        np.diag([1.0, 1.0, -1.0]),  # orthonormal, determinant -1
        np.eye(3) * 1.01,  # not orthonormal
        np.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),  # sheared
    ],
    ids=("reflection", "scaled", "sheared"),
)
def test_from_dcm_rejects_a_matrix_that_is_not_a_rotation(
    backend: str, kind: str, matrix: np.ndarray
) -> None:
    with pytest.raises(ValueError, match="proper rotation"):
        _parameters(backend, kind).from_dcm(matrix)


@pytest.mark.parametrize("kind", sorted(PARAMETERS))
def test_from_dcm_accepts_a_rotation_and_to_dcm_returns_an_array(backend: str, kind: str) -> None:
    angle = 0.7
    matrix = np.array(
        [
            [np.cos(angle), np.sin(angle), 0.0],
            [-np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    result = _parameters(backend, kind).from_dcm(matrix).to_dcm()
    # A plain array, as Quaternion.to_dcm returns, not a DCM object.
    assert type(result) is np.ndarray
    np.testing.assert_allclose(result, matrix, atol=1e-15)


# -------------------------------------------------------------------- Solver
def _split_solver(backend: str, orbital_dt: float, attitude_dt: float) -> Any:
    solver = _module(backend, "solver")
    propagation = _module(backend, "propagation")
    return solver.Solver(
        orbital=solver.OrbitalSolver(propagation.KeplerianOrbitalPropagator(orbital_dt)),
        attitude=solver.AttitudeSolver(propagation.RK4AttitudePropagator(attitude_dt)),
        tf=10.0,
    )


def test_split_solver_requires_one_step_for_orbit_and_attitude(backend: str) -> None:
    assert _split_solver(backend, 0.5, 0.5).tf == 10.0
    with pytest.raises(ValueError, match="^separate propagators require matching dt$"):
        _split_solver(backend, 1.0, 0.5)


def test_coupled_solver_keeps_an_omitted_tf_as_none(backend: str) -> None:
    solver = _module(backend, "solver")
    propagation = _module(backend, "propagation")
    coupled = solver.CoupledSolver(propagation.CoupledRK4Propagator(0.5), tf=10.0)
    assert solver.Solver(coupled=coupled).tf is None
    assert solver.Solver(coupled=coupled, tf=10.0).tf == 10.0


# ------------------------------------------------------------------ read_shc
def test_read_shc_returns_one_coefficient_table_per_epoch(backend: str) -> None:
    path = str(KERNELS / "environment/magnetic_field_model/igrf14/IGRF14.shc")
    expected_epochs, expected_g, expected_h = magnetic_field_model.read_shc(path, 1, 13)
    model = _module(backend, "environment.magnetic_field_model.magnetic_field_model")
    epochs, g, h = model.read_shc(path, 1, 13)
    assert np.shape(g) == np.shape(h) == (len(epochs), 14, 14)
    np.testing.assert_array_equal(epochs, expected_epochs)
    np.testing.assert_allclose(g, expected_g, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(h, expected_h, rtol=1e-14, atol=0.0)
    # One epoch's tables are what the field function of the same module takes.
    position = np.array([6.9e6, 1.0e5, -2.0e5])
    field = model.magnetic_field_inertial_tesla(position, 2460000.5, g[-1], h[-1], 13)
    reference = magnetic_field_model.magnetic_field_inertial_tesla(
        position, 2460000.5, expected_g[-1], expected_h[-1], 13
    )
    np.testing.assert_allclose(field, reference, rtol=1e-11)


# ---------------------------------------------------------- MEKF references
FIELD = np.array([0.6, -0.3, 0.74])
RATE = np.array([0.02, -0.03, 0.05])
GYRO_BIAS = np.array([0.001, -0.002, 0.0005])
GYRO_CHOLESKY = np.diag([1e-3, 1.5e-3, 2e-3])
MAG_CHOLESKY = np.eye(3) * 1e-3
PSD = np.eye(3) * 1e-6
# A 0.2 rad attitude error about x for the magnetometer to correct.
PRIOR = (
    np.array([np.cos(0.1), np.sin(0.1), 0.0, 0.0]),
    RATE + 0.002,
    np.diag([0.04] * 3 + [1e-4] * 3),
)
READINGS = np.concatenate((RATE + GYRO_BIAS, FIELD))


def _python_sensor_config() -> Any:
    """A gyroscope and a magnetometer as the Python and Rust kernels take them."""
    sensors: Any = [
        Gyroscope(
            np.zeros(3), IDENTITY, IDENTITY, 10.0, GYRO_CHOLESKY @ GYRO_CHOLESKY.T, GYRO_BIAS
        ),
        Magnetometer(
            np.zeros(3), IDENTITY, IDENTITY, 10.0, MAG_CHOLESKY @ MAG_CHOLESKY.T, np.zeros(3)
        ),
    ]
    # prepare_sensors needs the two models to be set. It does not call them.
    models: Any = object()
    return prepare_sensors(sensors, Environment(magnetic_field=models, ephemeris=models))


def _mekf_step(backend: str, references: np.ndarray) -> tuple[np.ndarray, ...]:
    estimator = _module(backend, "hardware.ADCS_subsystem.estimator.attitude_estimator")
    if backend != "cpp":
        step = attitude_mekf.step if backend == "python" else estimator.step
        return step(*PRIOR, PSD, 0.1, READINGS, _python_sensor_config(), references=references)
    # C++ has no references array: each direction sensor holds its own row.
    gyro, mag = estimator.Sensor(), estimator.Sensor()
    gyro.code, gyro.offset, gyro.orientation = 0, 0, IDENTITY
    gyro.noise_cholesky, gyro.bias = GYRO_CHOLESKY, GYRO_BIAS
    mag.code, mag.offset, mag.orientation = 1, 3, IDENTITY
    mag.noise_cholesky, mag.saturation, mag.reference = MAG_CHOLESKY, 10.0, references[0]
    return estimator.step(*PRIOR, PSD, 0.1, READINGS, [gyro, mag])


def test_mekf_step_reads_the_first_three_reference_rows(backend: str) -> None:
    # Rows: inertial magnetic field, vector to the Sun, vector to the Earth centre.
    three = np.array([FIELD, [1.5e11, 0.0, 0.0], [0.0, -7.0e6, 0.0]])
    expected = attitude_mekf.step(
        *PRIOR, PSD, 0.1, READINGS, _python_sensor_config(), references=three
    )
    # The magnetometer moved the estimate, so row 0 was read.
    assert abs(expected[0][1] - np.sin(0.1)) > 1e-3
    # attitude_references() appends a fourth row with the illumination. The
    # MEKF does not read it.
    four = np.vstack((three, [0.37, 5.0, -2.0]))
    for references in (three, four):
        q, w, p = _mekf_step(backend, references)
        np.testing.assert_allclose(q, expected[0], rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(w, expected[1], rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(p, expected[2], rtol=1e-10, atol=1e-20)


# ------------------------------------- sequential UKF and SRUKF constructors
def _constructor_arguments(cls: Any) -> list[str]:
    try:
        return list(inspect.signature(cls).parameters)
    except (TypeError, ValueError):
        # pybind11 writes the signature on the first line of the docstring.
        line = (cls.__init__.__doc__ or "").splitlines()[0]
        return re.findall(r"(?:\(|, )\*{0,2}(\w+)(?=: |[,)])", line)[1:]


@pytest.mark.parametrize("name", SEQUENTIAL_FILTERS)
def test_sequential_filter_constructor_lists_its_options_in_python_order(
    backend: str, name: str
) -> None:
    arguments = _constructor_arguments(getattr(_module(backend, "hardware.ADCS_subsystem"), name))
    reference = _constructor_arguments(getattr(_module("python", "hardware.ADCS_subsystem"), name))
    assert reference[6:10] == [
        "kappa",
        "fine_sensor_underweighting",
        "fine_sensor_no_reading_update",
        "record",
    ]
    assert arguments == reference


@pytest.mark.parametrize("name", SEQUENTIAL_FILTERS)
def test_sequential_filter_options_by_position_follow_python_order(backend: str, name: str) -> None:
    cls = getattr(_module(backend, "hardware.ADCS_subsystem"), name)
    state = (IDENTITY, np.zeros(3), np.eye(6) * 1e-4, 1e-10)
    try:
        cls(*state, 0.5)
    except TypeError:
        return  # the options are keyword-only, as on the Python backend
    estimator = cls(*state, 0.5, 2.0, 1.0, False, True, ("estimated_attitude",))
    assert (estimator.alpha, estimator.beta, estimator.kappa) == (0.5, 2.0, 1.0)
    assert estimator.fine_sensor_underweighting is False
    assert estimator.fine_sensor_no_reading_update is True
    assert set(estimator.record) == {"estimated_attitude"}


# ------------------------------------------------------------ smaller items
def test_base_atmosphere_density_is_not_implemented(backend: str) -> None:
    model = _module(backend, ATMOSPHERIC_DENSITY)
    with pytest.raises(NotImplementedError):
        model.atmospheric_density(np.array([7.0e6, 0.0, 0.0]), 2451545.0)


@pytest.mark.parametrize("seed", ["7", None, 1.0, 1.5, True, -1, 2**64, [3]])
def test_validate_seed_raises_value_error_for_every_invalid_seed(backend: str, seed: Any) -> None:
    validate_seed = _module(backend, VALIDATE_SEED[backend]).validate_seed
    with pytest.raises(ValueError, match=r"integer in \[0, 2\*\*64\)"):
        validate_seed(seed)
    assert int(validate_seed(2**64 - 1)) == 2**64 - 1


@pytest.mark.parametrize(
    "model", ["FixedBias", "LinearDrift", "RandomWalkBias", "ScaleFactorError"]
)
def test_named_bias_apply_needs_one_value_per_component(backend: str, model: str) -> None:
    bias = getattr(_module(backend, "bias"), model)(0.5)
    assert np.shape(bias.apply([10.0], 0.0)) == (1,)
    for value in ([10.0, 20.0], [[10.0]], 10.0):
        with pytest.raises(ValueError, match="matching shapes"):
            bias.apply(value, 0.0)


def test_recorded_rows_takes_times_s_by_keyword(backend: str) -> None:
    recorded_rows = _module(backend, RECORDED_ROWS[backend]).recorded_rows
    rows = recorded_rows(times_s=np.arange(7) * 0.5, dt=0.5, every=2)
    np.testing.assert_array_equal(rows, [0, 2, 4, 6])


def test_de421_takes_the_observer_by_keyword_only(backend: str) -> None:
    ephemeris = _module(backend, "environment.ephemeris").DE421()
    epoch = 2460000.5
    # The Moon is about 1 au from the Sun and 0.0026 au from the Earth.
    assert np.linalg.norm(ephemeris.position_eci("moon", epoch, observer="sun")) > 1.4e8
    assert np.linalg.norm(ephemeris.position_eci("moon", epoch)) < 4.1e5
    for method in (ephemeris.position_eci, ephemeris.velocity_eci, ephemeris.state_eci):
        with pytest.raises(TypeError):
            method("moon", epoch, "sun")
