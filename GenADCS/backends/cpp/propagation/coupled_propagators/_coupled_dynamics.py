"""Prepare C backend model data for the native coupled integrators."""
from types import SimpleNamespace

from GenADCS.backends.shared.space_weather import estimator_needs_drag, space_weather_runtime
import numpy as np
from GenADCS.backends.cpp.dynamics._body_disturbances import prepare_body_disturbances
from GenADCS.backends.shared.validation import (
    is_builtin_dynamics_model,
    is_builtin_environment_model,
)
from GenADCS.backends.cpp.dynamics._geometry import prepare_panels
from GenADCS.backends.cpp.hardware.ADCS_subsystem.actuators.magnetorquer import magnetorquer_axis
from GenADCS.backends.cpp.hardware.ADCS_subsystem.actuators.reaction_wheel import reaction_wheel_axis
from GenADCS.backends.shared.ephemeris import ephemeris_path

SECONDS_PER_DAY = 86400.0

_SUPPORTED_FORCE_NAMES = frozenset({
    "ZonalForceModel",
    "ProjectedAreaDragForceModel",
    "SentmanDragForceModel",
    "ProjectedAreaSRPForceModel",
    "LunisolarForceModel",
    "BodyFixedForceModel",
})
_SUPPORTED_TORQUE_NAMES = frozenset({
    "StaticGravityGradientModel",
    "ProjectedAreaDragTorqueModel",
    "SentmanDragTorqueModel",
    "ProjectedAreaSRPTorqueModel",
    "StaticResidualDipoleModel",
    "ConstantTorqueModel",
})

_ATMOSPHERE_KINDS = {"NRLMSISE00": 1, "SMADAtmosphere": 2}


def _atmosphere_fields(atmosphere, has_drag):
    """Select the native drag atmosphere; drag with any other model raises."""
    if atmosphere is None:
        if has_drag:
            raise ValueError("drag requires environment.atmosphere")
        return {"atmosphere_kind": 0, "atmosphere_altitude_km": np.empty(0), "atmosphere_density": np.empty(0)}
    kind = _ATMOSPHERE_KINDS.get(type(atmosphere).__name__, 0)
    if has_drag and not is_builtin_environment_model(atmosphere, _ATMOSPHERE_KINDS):
        raise ValueError("compiled drag requires environment.atmosphere=NRLMSISE00() or SMADAtmosphere()")
    if kind == 2:
        return {
            "atmosphere_kind": 2,
            "atmosphere_altitude_km": np.ascontiguousarray(atmosphere.altitude_range, dtype=np.float64),
            "atmosphere_density": np.ascontiguousarray(atmosphere.rho_range, dtype=np.float64),
        }
    return {"atmosphere_kind": kind, "atmosphere_altitude_km": np.empty(0), "atmosphere_density": np.empty(0)}


def _same_array(actual, expected):
    """Equal up to rounding, so a model prepared by another backend's helper still matches."""
    actual = np.asarray(actual, dtype=np.float64)
    return actual.shape == expected.shape and bool(np.allclose(actual, expected, rtol=1e-12, atol=1e-15))


def _check_model_geometry(panel_models, gravity_gradient, third_body, panels, inertia, mass, ephemeris):
    """Refuse models built from another geometry than ``satellite.geometry``.

    The native kernels use the satellite's panels, inertia and mass, while the
    recorded diagnostics evaluate the models themselves, so the two must
    agree. The checks and messages are those of the Python backend.
    """
    normals, arms, areas, coefficients = panels
    for flag, model in panel_models:
        if model is None:
            continue
        same = (
            _same_array(model.normals_b, normals)
            and _same_array(model.arms_b, arms)
            and _same_array(model.areas, areas)
        )
        # Sentman computes its coefficients; only the panels must match.
        if same and not type(model).__name__.startswith("Sentman"):
            if flag.startswith("drag"):
                same = _same_array(model.drag_coefficients, coefficients[:, 0])
            else:
                same = _same_array(model.optical_coefficients, coefficients[:, 1:4])
        if not same:
            raise ValueError(f"{flag}_model geometry differs from satellite.geometry")
    if gravity_gradient is not None and not _same_array(gravity_gradient.inertia_b, inertia):
        raise ValueError("gravity_gradient_model inertia differs from satellite.geometry")
    if third_body is not None or any(
        flag.startswith("srp") and model is not None for flag, model in panel_models
    ):
        if not is_builtin_environment_model(ephemeris, ("DE421",)):
            raise ValueError("compiled SRP and third-body forces require environment.ephemeris=DE421()")
    if third_body is not None:
        if third_body.mass != mass or not is_builtin_environment_model(
            third_body.ephemeris, ("DE421",)
        ):
            raise ValueError(
                "third_body_model mass or ephemeris differs from the simulation configuration"
            )


def _prepare(satellite, environment, dynamics, *, is_model=False):
    from GenADCS.backends.shared.magnetic_setup import check_magnetic_model

    check_magnetic_model(satellite.adcs, environment.magnetic_field, native=True)
    forces = dynamics.forces
    torques = dynamics.torques
    geometry = satellite.geometry
    mass = float(geometry.mass)
    inertia = np.ascontiguousarray(geometry.inertia, dtype=np.float64)
    if not np.isfinite(mass) or mass <= 0 or inertia.shape != (3, 3) or not np.all(np.isfinite(inertia)):
        raise ValueError("geometry requires positive finite mass and finite 3x3 inertia")
    if not np.allclose(inertia, inertia.T) or np.linalg.eigvalsh(inertia).min() <= 0:
        raise ValueError("geometry.inertia must be symmetric positive definite")
    from GenADCS.backends.shared.validation import validate_wheel_misalignment, validate_wheel_torque

    wheels = satellite.adcs.reaction_wheels
    validate_wheel_misalignment(wheels)
    validate_wheel_torque(wheels, is_model=is_model)
    wheel_axes = np.ascontiguousarray(
        np.array([reaction_wheel_axis(w.orientation) for w in wheels], dtype=np.float64).reshape((-1, 3))
    )
    wheel_inertias = np.ascontiguousarray(
        np.array([w.rotational_inertia for w in wheels], dtype=np.float64)
    )
    wheel_max_momentum = np.ascontiguousarray(
        np.array([w.max_momentum for w in wheels], dtype=np.float64)
    )
    wheel_torque_limits = np.asarray([w.max_torque for w in wheels], dtype=np.float64)
    if (
        not np.all(np.isfinite(wheel_inertias))
        or np.any(wheel_inertias <= 0.0)
        or not np.all(np.isfinite(wheel_torque_limits))
        or np.any(wheel_torque_limits <= 0.0)
        or not np.all(np.isfinite(wheel_max_momentum))
        or np.any(wheel_max_momentum <= 0.0)
    ):
        raise ValueError("wheel axes, inertias and limits must be finite and valid")
    wheel_commands = np.zeros(len(wheels), dtype=np.float64)
    bus_inertia = inertia.copy()
    for i in range(len(wheels)):
        bus_inertia -= wheel_inertias[i] * np.outer(wheel_axes[i], wheel_axes[i])
    if np.linalg.eigvalsh(bus_inertia).min() <= 0:
        raise ValueError("inertia excluding wheel rotors must be positive definite")
    inverse_bus_inertia = np.ascontiguousarray(np.linalg.inv(bus_inertia))
    mtqs = satellite.adcs.magnetorquers
    mtq_axes = np.ascontiguousarray(
        np.array([magnetorquer_axis(m.orientation) for m in mtqs], dtype=np.float64).reshape((-1, 3))
    )
    mtq_max_dipole = np.ascontiguousarray(
        np.array([m.max_dipole for m in mtqs], dtype=np.float64)
    )
    if not np.all(np.isfinite(mtq_max_dipole)) or np.any(mtq_max_dipole <= 0.0):
        raise ValueError("max_dipole must be finite and positive")
    dipole_commands = np.zeros(len(mtqs), dtype=np.float64)
    thrusters = getattr(satellite.adcs, "thrusters", ()) or ()
    com = np.asarray(getattr(geometry, "center_of_mass", np.zeros(3)), dtype=np.float64)
    if thrusters:
        axes = []
        for thr in thrusters:
            axis = np.asarray(thr.orientation, dtype=np.float64)
            norm = float(np.linalg.norm(axis))
            if not np.isfinite(norm) or norm <= 0.0:
                raise ValueError("thruster orientation must be a nonzero finite vector")
            axis = axis / norm
            rx, ry, rz = (float(thr.misalignment[0]), float(thr.misalignment[1]), float(thr.misalignment[2]))
            if rx != 0.0 or ry != 0.0 or rz != 0.0:
                cx, sx = np.cos(rx), np.sin(rx)
                cy, sy = np.cos(ry), np.sin(ry)
                cz, sz = np.cos(rz), np.sin(rz)
                rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
                rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
                rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                axis = rot_z @ (rot_y @ (rot_x @ axis))
                axis = axis / np.linalg.norm(axis)
            axes.append(axis)
        thruster_axes = np.ascontiguousarray(np.vstack(axes))
        thruster_arms = np.ascontiguousarray(
            np.array([thr.position for thr in thrusters], dtype=np.float64) - com
        )
        thruster_thrust = np.ascontiguousarray(
            np.array([max(0.0, thr.thrust + thr.bias) for thr in thrusters], dtype=np.float64)
        )
        thruster_enabled = [bool(thr.enabled) for thr in thrusters]
    else:
        thruster_axes = np.zeros((0, 3), dtype=np.float64)
        thruster_arms = np.zeros((0, 3), dtype=np.float64)
        thruster_thrust = np.zeros(0, dtype=np.float64)
        thruster_enabled = []
    body = environment.planetary_body
    mu, radius = float(body.gravitational_parameter), float(body.reference_radius)
    if not np.isfinite(mu) or not np.isfinite(radius) or mu <= 0 or radius <= 0:
        raise ValueError("planetary body requires positive finite mu and radius")
    if any(not is_builtin_dynamics_model(model, _SUPPORTED_FORCE_NAMES) for model in forces):
        raise TypeError("dynamics.forces contains an unsupported force model")
    if any(not is_builtin_dynamics_model(model, _SUPPORTED_TORQUE_NAMES) for model in torques):
        raise TypeError("dynamics.torques contains an unsupported torque model")
    pick = lambda models, name: next((m for m in models if type(m).__name__ == name), None)
    if sum(type(m).__name__ in _DRAG_FORCE_NAMES for m in forces) > 1:
        raise ValueError("dynamics.forces may contain at most one drag force model")
    if sum(type(m).__name__ in _DRAG_TORQUE_NAMES for m in torques) > 1:
        raise ValueError("dynamics.torques may contain at most one drag torque model")
    # The native kernels apply one instance of each model type, so a second
    # one would be dropped. Constant torques and body-fixed forces are summed.
    for label, models, single_names in (("forces", forces, _SINGLE_FORCE_NAMES), ("torques", torques, _SINGLE_TORQUE_NAMES)):
        for name in single_names:
            if sum(type(m).__name__ == name for m in models) > 1:
                raise ValueError(f"dynamics.{label} may contain at most one {name}")
    df = next((m for m in forces if type(m).__name__ in _DRAG_FORCE_NAMES), None)
    dt = next((m for m in torques if type(m).__name__ in _DRAG_TORQUE_NAMES), None)
    sf = pick(forces, "ProjectedAreaSRPForceModel")
    st = pick(torques, "ProjectedAreaSRPTorqueModel")
    gg = pick(torques, "StaticGravityGradientModel")
    rd = pick(torques, "StaticResidualDipoleModel")
    tb = pick(forces, "LunisolarForceModel")
    zm = pick(forces, "ZonalForceModel")
    has_drag = bool(df or dt)
    atmosphere_fields = _atmosphere_fields(environment.atmosphere, has_drag)
    if (sf or st or tb) and environment.ephemeris is None:
        raise ValueError("SRP and third-body models require environment.ephemeris")
    if rd and environment.magnetic_field is None:
        raise ValueError("residual dipole requires environment.magnetic_field")
    normals, arms, areas, coefficients = prepare_panels(geometry)
    _check_model_geometry(
        (("drag_force", df), ("drag_torque", dt), ("srp_force", sf), ("srp_torque", st)),
        gg, tb, (normals, arms, areas, coefficients), inertia, mass, environment.ephemeris,
    )
    disturbances = prepare_body_disturbances(forces, torques, com)
    return SimpleNamespace(
        **disturbances,
        disturbance_seed=0,
        mu=mu, radius=radius, mass=mass, inertia=inertia,
        ephemeris_path=ephemeris_path(environment.ephemeris, tb, mass),
        star_catalogue=getattr(environment, "star_catalogue", None),
        inverse_inertia=np.linalg.inv(inertia), inverse_bus_inertia=inverse_bus_inertia,
        zonals=np.ascontiguousarray(zm.coefficients_for_radius(radius) if zm else np.zeros(5)),
        **atmosphere_fields,
        drag_force=bool(df), drag_torque=bool(dt), srp_force=bool(sf), srp_torque=bool(st),
        gravity_gradient=bool(gg), residual_dipole=bool(rd), third_body=bool(tb),
        normals=normals, arms=arms, areas=areas,
        drag_coefficients=np.ascontiguousarray(coefficients[:, 0]),
        optical_coefficients=np.ascontiguousarray(coefficients[:, 1:4]),
        **_sentman_fields(df, dt),
        dipole=np.ascontiguousarray(rd.dipole_b if rd else np.zeros(3)),
        **space_weather_runtime(
            environment.atmosphere, include_record=has_drag or estimator_needs_drag(satellite.adcs)
        ),
        magnetic_kind=(2 if type(environment.magnetic_field).__name__ == "CHAOS8" else 3 if type(environment.magnetic_field).__name__ == "WMM" else 1) if environment.magnetic_field is not None else 0,
        magnetic_include_static=bool(getattr(environment.magnetic_field, "include_static", True)),
        wheel_axes=wheel_axes, wheel_inertias=wheel_inertias,
        wheel_commands=wheel_commands, wheel_max_momentum=wheel_max_momentum,
        mtq_axes=mtq_axes, mtq_max_dipole=mtq_max_dipole, dipole_commands=dipole_commands,
        thruster_axes=thruster_axes, thruster_arms=thruster_arms,
        thruster_thrust=thruster_thrust, thruster_enabled=thruster_enabled,
    )


_SINGLE_FORCE_NAMES = ("ZonalForceModel", "LunisolarForceModel", "ProjectedAreaSRPForceModel")
_SINGLE_TORQUE_NAMES = ("StaticGravityGradientModel", "StaticResidualDipoleModel", "ProjectedAreaSRPTorqueModel")
_DRAG_FORCE_NAMES = ("ProjectedAreaDragForceModel", "SentmanDragForceModel")
_DRAG_TORQUE_NAMES = ("ProjectedAreaDragTorqueModel", "SentmanDragTorqueModel")


def _sentman_fields(drag_force_model, drag_torque_model):
    """Select the drag model and gas-surface parameters for the native runtime."""
    models = [m for m in (drag_force_model, drag_torque_model)
              if type(m).__name__ in ("SentmanDragForceModel", "SentmanDragTorqueModel")]
    parameters = np.zeros(4)
    for model in models:
        values = np.array([model.gas_temperature, model.wall_temperature,
                           model.accommodation, model.molecular_mass_amu], dtype=np.float64)
        if model is models[0]:
            parameters = values
        elif not np.array_equal(values, parameters):
            raise ValueError("Sentman drag force and torque models must share gas-surface parameters")
    return {
        "sentman_force": type(drag_force_model).__name__ == "SentmanDragForceModel",
        "sentman_torque": type(drag_torque_model).__name__ == "SentmanDragTorqueModel",
        "sentman_parameters": np.ascontiguousarray(parameters),
    }
