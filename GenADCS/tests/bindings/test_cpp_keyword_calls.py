"""C++ bindings must take the Python backend's argument names as keywords."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import GenADCS.backends

CPP = Path(GenADCS.backends.__file__).parent / "cpp"

HELPERS = "helpers.math._helpers"
ENVIRONMENT = "environment._environment"
DYNAMICS = "dynamics._dynamics"
SUBSYSTEM = "hardware.ADCS_subsystem._adcs_subsystem"
ESTIMATOR = "hardware.ADCS_subsystem.estimator.attitude_estimator._attitude_estimator"
# Python backend modules that set the argument names.
ROTATIONS = "helpers.math.rotations."
PARAMETER = ROTATIONS + "_parameter_base:RotationParameter."
FILTERS = "hardware.ADCS_subsystem.estimator.attitude_estimator."
MAGNETIC = "environment.magnetic_field_model."
EPHEMERIS = "environment.ephemeris.ephemeris_model"

Q = np.array([0.8, 0.2, -0.4, 0.4])
Q2 = np.array([0.5, -0.5, 0.5, 0.5])
W = np.array([0.01, -0.02, 0.03])
V = np.array([1.0, -2.0, 0.5])
AXIS = np.array([0.0, 0.6, 0.8])
MRP = np.array([0.1, 0.2, -0.1])
R = np.array([7.0e6, 1.0e5, 2.0e5])
SUN = np.array([1.2e11, 8.0e10, 3.0e10])
MOON = np.array([3.0e8, -2.0e8, 1.0e8])
JD = 2460800.5
MU = 3.986004418e14
RADIUS = 6.378137e6
ZONAL = np.array([1.08e-3, -2.5e-6, -1.6e-6, -2.3e-7, 5.4e-7])
INERTIA = np.diag([1.0, 2.0, 3.0])
DCM_A = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
DCM_B = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
NORMALS = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
ARMS = np.array([[0.1, 0.0, 0.0], [0.0, 0.2, 0.0]])
AREAS = np.array([0.3, 0.2])
CD = np.array([2.2, 2.4])
NOISE = np.eye(3) * 1e-4

# Argument groups, in the order the functions take them.
GAS: dict[str, Any] = {
    "gas_temperature": 900.0,
    "wall_temperature": 300.0,
    "accommodation": 0.9,
    "molecular_mass_amu": 16.0,
}
FLOW: dict[str, Any] = {
    "velocity_relative_i": V * 1e3,
    "q_b_from_i": Q,
    "density": 1e-12,
    "normals_b": NORMALS,
}
POINT: dict[str, Any] = {"position_inertial_m": R, "epoch_jd": JD}
BODY: dict[str, Any] = {"body_id": 2, "epoch_jd": JD}
GRAVITY: dict[str, Any] = {
    **POINT,
    "gravitational_parameter_m3_s2": MU,
    "reference_radius_m": RADIUS,
    "zonal_coefficients": ZONAL,
}
EKF: dict[str, Any] = {"q": Q, "w": W, "p": np.eye(7) * 1e-2}
MEKF: dict[str, Any] = {"q": Q, "w": W, "p": np.eye(6) * 1e-2}
AUGMENTED: dict[str, Any] = {"q": Q, "w": W, "aug_state": np.zeros(0), "p": np.eye(6) * 1e-2}
PREDICT: dict[str, Any] = {"acceleration_psd": np.eye(3) * 1e-6, "dt": 0.5}
STEP: dict[str, Any] = {**PREDICT, "readings": np.zeros(0), "sensor_config": []}
GYRO: dict[str, Any] = {"measured_rate": W * 1.1, "mounting": DCM_A, "covariance": NOISE}
TRACKER: dict[str, Any] = {"measured_quaternion": Q2, "mounting_quaternion": Q, "covariance": NOISE}
RESIDUAL: dict[str, Any] = {"residual": np.array([1e-3, 2e-3, -1e-3])}

Arguments = dict[str, Any] | Callable[[], dict[str, Any]]


@dataclass(frozen=True)
class Call:
    """One bound function, its arguments in positional order, and its Python twin."""

    module: str
    name: str
    arguments: Arguments
    # "module:name" of the Python backend callable that sets the argument names.
    twin: str = ""
    # Builds the object for a method. Its class may be a base of the object's type.
    receiver: Callable[[Any], Any] | None = None
    # Turns a returned object into values that can be compared.
    view: Callable[[Any], Any] | None = None


def same_name(module: str, twin: str, cases: dict[str, Arguments], prefix: str = "") -> list[Call]:
    """Functions whose Python twin has the same name, less ``prefix``, in one module."""
    return [Call(module, prefix + name, value, f"{twin}:{name}") for name, value in cases.items()]


def environment_methods(
    kind: str, twin: str, receiver: Callable[[Any], Any], cases: dict[str, Arguments]
) -> list[Call]:
    """Methods of one class, called on the object that ``receiver`` builds."""
    return [
        Call(ENVIRONMENT, f"{kind}.{name}", value, twin and twin + name, receiver)
        for name, value in cases.items()
    ]


def cpp(module: str) -> Any:
    return import_module(f"GenADCS.backends.cpp.{module}")


def from_python(kind: str) -> Callable[[], dict[str, Any]]:
    def build() -> dict[str, Any]:
        state = import_module("GenADCS.backends.python.state")
        attitude = state.AttitudeState(Q, W)
        orbit = state.OrbitalState.from_cartesian(R, [0.0, 7500.0, 0.0], JD)
        internal = state.InternalState([0.1, 0.2])
        values = {
            "AttitudeState": attitude,
            "OrbitalState": orbit,
            "InternalState": internal,
            "WheelMomentumState": state.WheelMomentumState(wheel_momentum=[0.1, 0.2]),
            "State": state.State(attitude, orbit, internal),
        }
        return {"state": values[kind]}

    return build


def orbit_with_ephemeris(api: Any) -> Any:
    return api.OrbitalState.from_cartesian(R, [0.0, 7500.0, 0.0], JD, cpp("environment").DE421())


def sample(estimator: str, size: int) -> Callable[[], dict[str, Any]]:
    return lambda: {
        "estimator": getattr(cpp(ESTIMATOR), estimator)(Q, W, np.eye(size) * 1e-2, 1e-6),
        "times": np.array([0.0, 1.0, 2.0]),
        "truth": np.tile(np.concatenate((Q, W)), (3, 1)),
        "readings": np.zeros((3, 0)),
        "sensors": [],
        "interval": 1.0,
        "fields": {"estimated_attitude", "estimated_rate"},
    }


def solver_step() -> dict[str, Any]:
    state, hardware = cpp("state"), cpp("hardware")
    orbit = state.OrbitalState.from_cartesian(R, [0.0, 7500.0, 0.0], JD)
    return {
        "state": state.State(state.AttitudeState(Q, W), orbit),
        "satellite": hardware.Satellite(hardware.SatelliteGeometry(10.0, INERTIA)),
        "environment": cpp("environment").Environment(),
        "dynamics": cpp("config").DynamicsConfig(),
    }


def coupled_solver(api: Any) -> Any:
    propagator = cpp("propagation").CoupledRK4Propagator(0.25)
    return api.CoupledSolver(propagator, tf=0.5, progress=False)


def rotation(name: str, kind: str, value: Any) -> Callable[[], dict[str, Any]]:
    """Pass a C++ rotation object as the one argument ``name``."""
    return lambda: {name: getattr(cpp(HELPERS), kind)(value)}


def rotation_receiver(kind: str, value: Any) -> Callable[[Any], Any]:
    return lambda api: getattr(api, kind)(value)


def attitude_view(state: Any) -> Any:
    return state.orientation, state.rates


def orbit_view(state: Any) -> Any:
    return state.position, state.velocity, state.julian_date


def wheel_view(state: Any) -> Any:
    return state.wheel_momentum


def state_view(state: Any) -> Any:
    return attitude_view(state.attitude), orbit_view(state.orbit), wheel_view(state.internal)


def estimate_view(state: Any) -> Any:
    return state.quaternion, state.rate, state.covariance


# Class, Python twin, and two different values for its constructor.
ROTATION_CLASSES = (
    ("DCM", ROTATIONS + "dcm.dcm:DCM.", DCM_A, DCM_B),
    ("Quaternion", ROTATIONS + "quaternion.quaternion:Quaternion.", Q, Q2),
    ("ModifiedRodriguesParameters", PARAMETER, MRP, MRP * 2.0),
    ("RodriguesParameters", PARAMETER, MRP, MRP * 2.0),
)
TIME_SCALES = ("utc", "tai", "tt", "tdb", "ut1")

CALLS = [
    # State conversions exist only in the native backends.
    Call("_state", "AttitudeState.from_python", from_python("AttitudeState"), view=attitude_view),
    Call("_state", "InternalState.from_python", from_python("InternalState"), view=wheel_view),
    Call(
        "_state",
        "WheelMomentumState.from_python",
        from_python("WheelMomentumState"),
        view=wheel_view,
    ),
    Call("_state", "OrbitalState.from_python", from_python("OrbitalState"), view=orbit_view),
    Call("_state", "State.from_python", from_python("State"), view=state_view),
    Call(
        "_state",
        "OrbitalState.body_position",
        {"body": "moon"},
        "state.orbital_state:OrbitalState.body_position",
        orbit_with_ephemeris,
    ),
    *same_name(
        DYNAMICS,
        "dynamics.drag_model.sentman",
        {
            "validate_sentman_parameters": GAS,
            "sentman_speed_ratio": {
                "speed": 7500.0,
                "gas_temperature": 900.0,
                "molecular_mass_amu": 16.0,
            },
            "sentman_reemission_ratio": {
                "speed": 7500.0,
                "wall_temperature": 300.0,
                "accommodation": 0.9,
                "molecular_mass_amu": 16.0,
            },
            "sentman_drag_coefficients": {"velocity_b": V * 1e3, "normals_b": NORMALS, **GAS},
            "sentman_face_forces": {
                "velocity_b": V * 1e3,
                "density": 1e-12,
                "normals_b": NORMALS,
                "areas": AREAS,
                **GAS,
            },
            "sentman_drag_force": {**FLOW, "areas": AREAS, **GAS},
            "sentman_drag_torque": {**FLOW, "arms_b": ARMS, "areas": AREAS, **GAS},
        },
    ),
    *same_name(
        DYNAMICS,
        "dynamics.drag_model.projected_area",
        {
            "projected_area_drag_force": {**FLOW, "areas": AREAS, "drag_coefficients": CD},
            "projected_area_drag_torque": {
                **FLOW,
                "arms_b": ARMS,
                "areas": AREAS,
                "drag_coefficients": CD,
            },
        },
    ),
    Call(
        DYNAMICS,
        "lunisolar_acceleration",
        {
            "position_i": R,
            "sun_position_i": SUN,
            "moon_position_i": MOON,
            "sun_mu": 1.327e20,
            "moon_mu": 4.9e12,
        },
        "dynamics.third_body_model.lunisolar:lunisolar_acceleration",
    ),
    Call(
        DYNAMICS,
        "static_gravity_gradient_torque",
        {"position_i": R, "q_b_from_i": Q, "inertia_b": INERTIA, "mu": MU},
        "dynamics.gravity_gradient_model.static:static_gravity_gradient_torque",
    ),
    Call(
        DYNAMICS,
        "static_residual_dipole_torque",
        {"dipole_b": V, "magnetic_field_i": W * 1e-3, "q_b_from_i": Q},
        "dynamics.residual_dipole_model.static:static_residual_dipole_torque",
    ),
    Call(
        DYNAMICS,
        "zonal_gravity_force",
        {
            "position_i": R,
            "mass": 12.0,
            "epoch_jd": JD,
            "gravitational_parameter": MU,
            "reference_radius": RADIUS,
            "zonal_coefficients": ZONAL,
        },
        "dynamics.zonal_model.zonal:zonal_gravity_force",
    ),
    # Environment models. A base class is called on an object of a derived class.
    Call(
        ENVIRONMENT,
        "AtmosphericModel.density",
        POINT,
        "environment.atmosphere.SMAD.smad:SMADAtmosphere.density",
        lambda api: api.SMADAtmosphere(),
    ),
    *environment_methods(
        "MagneticFieldModel",
        MAGNETIC + "magnetic_field_model:MagneticFieldModel.",
        lambda api: api.IGRF14(),
        {"field": POINT, "field_inertial_tesla": POINT},
    ),
    *environment_methods(
        "CHAOS8",
        MAGNETIC + "chaos8.chaos8:CHAOS8.",
        lambda api: api.CHAOS8(),
        {"field": POINT, "field_inertial_tesla": POINT},
    ),
    *environment_methods(
        "IGRF14",
        MAGNETIC + "igrf14.igrf14:IGRF14.",
        lambda api: api.IGRF14(),
        {"field": POINT, "field_inertial_tesla": POINT},
    ),
    *environment_methods(
        "WMM",
        MAGNETIC + "wmm.wmm:WMM.",
        lambda api: api.WMM(),
        {"field": POINT, "field_inertial_tesla": POINT},
    ),
    *environment_methods(
        "DE421",
        "environment.ephemeris.de421.de421:DE421.",
        lambda api: api.DE421(),
        {"position": BODY, "velocity": BODY, "sun_position_eci": {"epoch_jd_tdb": JD}},
    ),
    # The Python kernels take the ephemeris tables as three more arguments.
    *same_name(
        ENVIRONMENT,
        EPHEMERIS,
        {
            "ephemeris_position": BODY,
            "ephemeris_velocity": BODY,
            "eclipse_state": {
                "spacecraft_position_m": R,
                "sun_position_m": SUN,
                "occulting_body_radius_m": RADIUS,
                "sun_radius_m": 6.957e8,
            },
        },
    ),
    Call(
        ENVIRONMENT,
        "gravity_acceleration_inertial_m_s2",
        GRAVITY,
        "environment.gravity.j_gravity_model:gravity_acceleration_inertial_m_s2",
    ),
    Call(
        ENVIRONMENT,
        "JGravityModel.acceleration_inertial_m_s2",
        GRAVITY,
        "environment.gravity.j_gravity_model:JGravityModel.acceleration_inertial_m_s2",
    ),
    Call(
        ENVIRONMENT, "_schmidt_table", {"nmax": 4}, MAGNETIC + "_spherical_harmonics:schmidt_table"
    ),
    # Hardware
    Call(
        SUBSYSTEM, "ADCSSubsystem.every_step", {"tick": 6}, "", lambda api: api.ADCSSubsystem(N=3)
    ),
    Call(
        SUBSYSTEM,
        "Controller.validate_sensors",
        {"sensors": []},
        "hardware.ADCS_subsystem.controllers.controller:Controller.validate_sensors",
        lambda api: api.NoController(),
    ),
    *same_name(
        SUBSYSTEM,
        "helpers.random.philox",
        {
            "_philox4x32": {"seed": 11, "tick": 7, "sensor": 5, "block": 3},
            "validate_seed": {"seed": 11},
        },
    ),
    # Estimators. The sample functions exist only in C++.
    Call(
        ESTIMATOR,
        "State",
        {"quaternion": Q, "rate": W, "covariance": NOISE},
        view=estimate_view,
    ),
    Call(ESTIMATOR, "sample_ekf", sample("AttitudeEKF", 7)),
    Call(ESTIMATOR, "sample", sample("AttitudeMEKF", 6)),
    Call(ESTIMATOR, "sample_ukf", sample("AttitudeSequentialUKF", 6)),
    Call(ESTIMATOR, "sample_srukf", sample("AttitudeSequentialSRUKF", 6)),
    Call(ESTIMATOR, "sample_batched_ukf", sample("AttitudeBatchedUKF", 6)),
    *same_name(
        ESTIMATOR,
        FILTERS + "attitude_ekf",
        {
            "predict": {**EKF, **PREDICT},
            "correct": {**EKF, **RESIDUAL, "h": np.eye(3, 7, 4), "covariance": NOISE},
            "step": {**EKF, **STEP},
        },
        prefix="ekf_",
    ),
    # The Python EKF has no gyro or star tracker kernel: these follow the MEKF names.
    *same_name(
        ESTIMATOR,
        FILTERS + "attitude_mekf",
        {"correct_gyro": {**EKF, **GYRO}, "correct_star_tracker": {**EKF, **TRACKER}},
        prefix="ekf_",
    ),
    *same_name(
        ESTIMATOR,
        FILTERS + "attitude_mekf",
        {
            "predict": {**MEKF, **PREDICT},
            "correct": {**MEKF, **RESIDUAL, "h": np.eye(3, 6, 3), "covariance": NOISE},
            "correct_gyro": {**MEKF, **GYRO},
            "correct_star_tracker": {**MEKF, **TRACKER},
            "step": {**MEKF, **STEP},
        },
    ),
    *same_name(
        ESTIMATOR,
        FILTERS + "augmented_attitude_mekf",
        {
            "predict_augmented": {
                **AUGMENTED,
                "acceleration_psd": np.eye(3) * 1e-6,
                "aug_psd": np.zeros(0),
                "aug_meta": [0] * 8,
                "nominal_inertia": INERTIA,
                "applied_torque": V * 1e-4,
                "wheel_momentum": W,
                "mag_field_i": V * 1e-5,
                "dt": 0.5,
            },
            "correct_augmented": {**AUGMENTED, **RESIDUAL, "h": np.eye(3, 6, 3), "r_cov": NOISE},
        },
    ),
    Call(
        "solver._solver",
        "CoupledSolver.step",
        solver_step,
        "solver.coupled_solver:CoupledSolver.step",
        coupled_solver,
        state_view,
    ),
    # Rotation classes
    *(
        Call(HELPERS, f"{kind}.{name}", arguments, twin + name, receiver)
        for kind, twin, first, second in ROTATION_CLASSES
        for name, arguments, receiver in (
            ("from_axis_angle", {"axis": AXIS, "angle": 0.3}, None),
            ("from_rotation_vector", {"rotation_vector": W * 10.0}, None),
            ("from_dcm", {"matrix": DCM_A}, None),
            ("multiply", rotation("other", kind, second), rotation_receiver(kind, first)),
            ("relative_to", rotation("reference", kind, second), rotation_receiver(kind, first)),
        )
    ),
    *(
        Call(HELPERS, f"{kind}.from_quaternion", rotation("quaternion", "Quaternion", Q), twin)
        for kind, twin in (
            ("DCM", ROTATIONS + "dcm.dcm:DCM.from_quaternion"),
            ("ModifiedRodriguesParameters", PARAMETER + "from_quaternion"),
            ("RodriguesParameters", PARAMETER + "from_quaternion"),
        )
    ),
    *(
        Call(
            HELPERS,
            f"{kind}.from_quaternion_array",
            {"quaternion": Q},
            PARAMETER + "from_quaternion_array",
        )
        for kind in ("ModifiedRodriguesParameters", "RodriguesParameters")
    ),
    *(
        Call(HELPERS, f"{kind}.{name}", arguments, twin + name, rotation_receiver(owner, value))
        for kind, twin, owner, value in (
            ("DCM", ROTATIONS + "dcm.dcm:DCM.", "DCM", DCM_A),
            ("Quaternion", ROTATIONS + "quaternion.quaternion:Quaternion.", "Quaternion", Q),
            ("_RotationParameter", PARAMETER, "ModifiedRodriguesParameters", MRP),
        )
        for name, arguments in (
            ("rotate", {"vector_i": V}),
            ("inertial_to_body", {"vector_i": V}),
            ("body_to_inertial", {"vector_b": V}),
        )
    ),
    # Rotation kernels. The quaternion ones are private in C++.
    *same_name(
        HELPERS,
        ROTATIONS + "quaternion.algebra",
        {
            "normalize_quaternion": {"q": Q * 2.0},
            "quaternion_norm": {"q": Q * 2.0},
            "jpl_to_hamilton": {"q_jpl": Q},
            "hamilton_to_jpl": {"q_hamilton": Q},
            "conjugate": {"q": Q},
            "inverse": {"q": Q},
            "multiply": {"p": Q, "q": Q2},
            "relative_quaternion": {"reference": Q, "target": Q2},
        },
        prefix="_",
    ),
    *same_name(
        HELPERS,
        ROTATIONS + "quaternion.conversions",
        {
            "rotate_vector": {"q": Q, "vector": V},
            "quaternion_to_dcm": {"q": Q},
            "dcm_to_quaternion": {"matrix": DCM_A},
            "axis_angle_to_quaternion": {"axis": AXIS, "angle": 0.3},
        },
        prefix="_",
    ),
    *same_name(
        HELPERS,
        ROTATIONS + "quaternion.interpolation",
        {
            "rotation_vector_to_quaternion": {"rotation_vector": W * 10.0},
            "quaternion_to_rotation_vector": {"q": Q},
            "slerp": {"q0": Q, "q1": Q2, "fraction": 0.25},
        },
    ),
    *same_name(
        HELPERS,
        ROTATIONS + "dcm.kernels",
        {
            "axis_angle_to_dcm": {"axis": AXIS, "angle": 0.3},
            "rotate_vector": {"dcm_b_from_i": DCM_A, "vector_i": V},
            "inverse_dcm": {"dcm_b_from_i": DCM_A},
            "compose_dcm": {"left": DCM_A, "right": DCM_B},
            "relative_dcm": {"target": DCM_A, "reference": DCM_B},
            "dcm_orthogonality_error": {"matrix": DCM_A * 1.01},
            "normalize_dcm": {"matrix": DCM_A * 1.01},
        },
    ),
    *same_name(
        HELPERS,
        ROTATIONS + "mrp.kernels",
        {
            "mrp_to_quaternion": {"parameters": MRP},
            "quaternion_to_mrp": {"quaternion": Q},
            "mrp_shadow_set": {"parameters": MRP},
        },
    ),
    *same_name(
        HELPERS,
        ROTATIONS + "rodrigues.kernels",
        {
            "rodrigues_to_quaternion": {"parameters": MRP},
            "quaternion_to_rodrigues": {"quaternion": Q},
        },
    ),
    # Other math helpers
    *same_name(
        HELPERS,
        "helpers.math.derivatives",
        {
            "quaternion_derivative": {"q_b_from_i": Q, "angular_velocity_b": W},
            "quaternion_rate_matrix": {"q_b_from_i": Q},
            "angular_velocity_from_quaternion_derivative": {
                "q_b_from_i": Q,
                "qdot_b_from_i": Q2 * 0.01,
            },
            "quaternion_normalization_jacobian": {"quaternion": Q * 2.0},
            "rotated_vector_quaternion_jacobian": {"q_b_from_i": Q, "vector_i": V},
            "quaternion_to_euler321": {"q_b_from_i": Q},
        },
    ),
    *same_name(
        HELPERS,
        "helpers.math.dynamics",
        {
            "rigid_body_angular_acceleration": {
                "angular_velocity_b": W,
                "torque_b": V * 1e-3,
                "inertia_b": INERTIA,
            },
            "wheel_coupled_angular_acceleration": {
                "angular_velocity_b": W,
                "wheel_momentum": np.array([0.01, 0.02]),
                "wheel_axes_b": NORMALS,
                "torque_b": V * 1e-3,
                "bus_inertia_b": INERTIA,
            },
        },
    ),
    *same_name(
        HELPERS,
        "helpers.math.vector",
        {
            "cross": {"a": V, "b": W},
            "norm": {"vector": V},
            "normalize": {"vector": V},
            "unit": {"vector": V},
            "skew": {"vector": V},
        },
    ),
    *same_name(
        HELPERS,
        "helpers.math.time.conversions",
        {
            "jd_to_calendar": {"jd": JD + 0.3},
            "jd_to_utc_calendar_fields": {"jd": JD + 0.3},
            "day_of_year": {"year": 2025, "month": 3, "day": 4},
            **{
                f"{source}_jd_to_{target}_jd": {f"{source}_jd": JD}
                | ({"dut1_seconds": 0.3} if "ut1" in (source, target) else {})
                for source in TIME_SCALES
                for target in TIME_SCALES
                if source != target
            },
        },
    ),
]


def same(left: Any, right: Any) -> bool:
    if isinstance(left, dict):
        first = cast(dict[Any, Any], left)
        return first.keys() == right.keys() and all(same(first[key], right[key]) for key in first)
    if isinstance(left, (tuple, list)):
        items = cast(Sequence[Any], left)
        return len(items) == len(right) and all(map(same, items, right))
    if left is None or isinstance(left, (bool, str)):
        return left == right
    return bool(np.array_equal(np.asarray(left), np.asarray(right), equal_nan=True))


def unchanged(value: Any) -> Any:
    return value


def python_names(twin: str) -> list[str]:
    module, _, path = twin.partition(":")
    target: Any = import_module(f"GenADCS.backends.python.{module}")
    for part in path.split("."):
        target = getattr(target, part)
    # Numba keeps the Python function when it compiles a kernel.
    signature = inspect.signature(getattr(target, "py_func", target))
    return [name for name in signature.parameters if name != "self"]


@pytest.mark.parametrize("call", CALLS, ids=lambda call: f"{call.module}.{call.name}")
def test_cpp_keyword_call_matches_positional_call(call: Call) -> None:
    folder = CPP.joinpath(*call.module.split(".")[:-1])
    stem = call.module.rpartition(".")[2]
    if not any((folder / (stem + suffix)).is_file() for suffix in EXTENSION_SUFFIXES):
        pytest.skip(f"the C++ extension {call.module} is not built")
    check(call, cpp(call.module))


def check(call: Call, api: Any) -> None:
    """Call one binding of ``api`` by position, by keyword and by reversed keyword."""
    target: Any = api
    for part in call.name.split("."):
        target = getattr(target, part)
    arguments = call.arguments() if callable(call.arguments) else call.arguments
    bound = () if call.receiver is None else (call.receiver(api),)
    view = call.view or unchanged

    positional = view(target(*bound, *arguments.values()))
    assert same(positional, view(target(*bound, **arguments)))
    # Keywords in reverse order show that each name is bound by name.
    assert same(positional, view(target(*bound, **dict(reversed(arguments.items())))))

    if call.twin:
        assert python_names(call.twin)[: len(arguments)] == list(arguments)
