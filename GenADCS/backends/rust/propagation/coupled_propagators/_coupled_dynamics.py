"""Prepare the fixed model data used by native coupled integration."""
from types import SimpleNamespace
import numpy as np
from GenADCS.backends.rust.dynamics._body_disturbances import prepare_body_disturbances
from GenADCS.backends.shared.actuator_records import prepare_actuators
from GenADCS.backends.shared.validation import (
    is_builtin_dynamics_model,
    is_builtin_environment_model,
    symmetric_geometry_inertia,
)
from GenADCS.backends.rust.dynamics._geometry import prepare_panels
from GenADCS.backends.shared._runtime_spec import (
    ATMOSPHERE_NONE,
    ATMOSPHERE_NRLMSISE00,
    ATMOSPHERE_SMAD,
    MAGNETIC_CHAOS8,
    MAGNETIC_IGRF14,
    MAGNETIC_NONE,
    MAGNETIC_WMM,
)
from GenADCS.backends.shared.space_weather import estimator_needs_drag, space_weather_runtime
from GenADCS.backends.shared.ephemeris import ephemeris_path
SECONDS_PER_DAY=86400.0
_FORCE_NAMES=frozenset({"ZonalForceModel","ProjectedAreaDragForceModel","SentmanDragForceModel","ProjectedAreaSRPForceModel","LunisolarForceModel","BodyFixedForceModel"})
_TORQUE_NAMES=frozenset({"StaticGravityGradientModel","ProjectedAreaDragTorqueModel","SentmanDragTorqueModel","ProjectedAreaSRPTorqueModel","StaticResidualDipoleModel","ConstantTorqueModel"})

SECONDS_PER_DAY = 86400.0
_FORCE_NAMES = frozenset(
    {
        "ZonalForceModel",
        "ProjectedAreaDragForceModel",
        "SentmanDragForceModel",
        "ProjectedAreaSRPForceModel",
        "LunisolarForceModel",
        "BodyFixedForceModel",
    }
)
_TORQUE_NAMES = frozenset(
    {
        "StaticGravityGradientModel",
        "ProjectedAreaDragTorqueModel",
        "SentmanDragTorqueModel",
        "ProjectedAreaSRPTorqueModel",
        "StaticResidualDipoleModel",
        "ConstantTorqueModel",
    }
)

_ATMOSPHERE_KINDS = {"NRLMSISE00": ATMOSPHERE_NRLMSISE00, "SMADAtmosphere": ATMOSPHERE_SMAD}


def _atmosphere_fields(atmosphere, has_drag):
    """Select the native drag atmosphere; drag with any other model raises."""
    if atmosphere is None:
        if has_drag:
            raise ValueError("drag requires environment.atmosphere")
        return {
            "atmosphere_kind": ATMOSPHERE_NONE,
            "atmosphere_altitude_km": np.empty(0),
            "atmosphere_density": np.empty(0),
        }
    kind = _ATMOSPHERE_KINDS.get(type(atmosphere).__name__, ATMOSPHERE_NONE)
    if has_drag and not is_builtin_environment_model(atmosphere, _ATMOSPHERE_KINDS):
        raise ValueError(
            "compiled drag requires environment.atmosphere=NRLMSISE00() or SMADAtmosphere()"
        )
    if kind == ATMOSPHERE_SMAD:
        return {
            "atmosphere_kind": ATMOSPHERE_SMAD,
            "atmosphere_altitude_km": np.ascontiguousarray(
                atmosphere.altitude_range, dtype=np.float64
            ),
            "atmosphere_density": np.ascontiguousarray(atmosphere.rho_range, dtype=np.float64),
        }
    return {"atmosphere_kind":kind,"atmosphere_altitude_km":np.empty(0),"atmosphere_density":np.empty(0)}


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
    geometry=satellite.geometry
    mass=float(geometry.mass)
    if not np.isfinite(mass) or mass<=0:
        raise ValueError("geometry.mass must be finite and positive")
    inertia=symmetric_geometry_inertia(geometry.inertia)
    if np.linalg.eigvalsh(inertia).min()<=0:
        raise ValueError("geometry.inertia must be positive definite")
    com = np.asarray(getattr(geometry, "center_of_mass", np.zeros(3)), dtype=np.float64)
    actuators = prepare_actuators(satellite.adcs, inertia, com, is_model=is_model)
    body=environment.planetary_body
    mu,radius=float(body.gravitational_parameter),float(body.reference_radius)
    if not np.isfinite(mu) or not np.isfinite(radius) or mu<=0 or radius<=0:
        raise ValueError("planetary body requires positive finite mu and radius")
    forces=tuple(dynamics.forces)
    torques=tuple(dynamics.torques)
    if any(not is_builtin_dynamics_model(model, _FORCE_NAMES) for model in forces):
        raise TypeError("dynamics.forces contains an unsupported force model")
    if any(not is_builtin_dynamics_model(model, _TORQUE_NAMES) for model in torques):
        raise TypeError("dynamics.torques contains an unsupported torque model")
    if sum(type(m).__name__ in _DRAG_FORCE_NAMES for m in forces)>1:
        raise ValueError("dynamics.forces may contain at most one drag force model")
    if sum(type(m).__name__ in _DRAG_TORQUE_NAMES for m in torques)>1:
        raise ValueError("dynamics.torques may contain at most one drag torque model")
    # The native kernels apply one instance of each model type, so a second
    # one would be dropped. Constant torques and body-fixed forces are summed.
    for label,models,single_names in (("forces",forces,_SINGLE_FORCE_NAMES),("torques",torques,_SINGLE_TORQUE_NAMES)):
        for name in single_names:
            if sum(type(m).__name__==name for m in models)>1:
                raise ValueError(f"dynamics.{label} may contain at most one {name}")
    def pick(models, names):
        return next((model for model in models if type(model).__name__ in names), None)

    drag_force_model = pick(forces, _DRAG_FORCE_NAMES)
    drag_torque_model = pick(torques, _DRAG_TORQUE_NAMES)
    srp_force_model = pick(forces, ("ProjectedAreaSRPForceModel",))
    srp_torque_model = pick(torques, ("ProjectedAreaSRPTorqueModel",))
    lunisolar = pick(forces, ("LunisolarForceModel",))
    zonal = pick(forces, ("ZonalForceModel",))
    residual_dipole = pick(torques, ("StaticResidualDipoleModel",))
    gravity_gradient = pick(torques, ("StaticGravityGradientModel",))

    has_drag = drag_force_model is not None or drag_torque_model is not None
    atmosphere_fields = _atmosphere_fields(environment.atmosphere, has_drag)
    needs_sun = any(model is not None for model in (srp_force_model, srp_torque_model, lunisolar))
    if needs_sun and environment.ephemeris is None:
        raise ValueError("SRP and third-body models require environment.ephemeris")
    if residual_dipole is not None and environment.magnetic_field is None:
        raise ValueError("residual dipole requires environment.magnetic_field")
    normals, arms, areas, coefficients = prepare_panels(geometry)
    _check_model_geometry(
        (("drag_force", drag_force_model), ("drag_torque", drag_torque_model),
         ("srp_force", srp_force_model), ("srp_torque", srp_torque_model)),
        gravity_gradient, lunisolar, (normals, arms, areas, coefficients),
        inertia, mass, environment.ephemeris,
    )
    magnetic=environment.magnetic_field
    disturbances=prepare_body_disturbances(forces,torques,com)
    return SimpleNamespace(
        onboard_inputs=getattr(satellite, "_onboard_inputs", None),
        onboard_member=getattr(satellite, "_onboard_member", 0),
        wheel_speed_config=getattr(satellite, "_wheel_speed_config", None),
        **disturbances,
        disturbance_seed=0,
        mass=mass,mu=mu,radius=radius,inertia=inertia,inverse_inertia=np.linalg.inv(inertia),
        zonals=np.ascontiguousarray(zonal.coefficients_for_radius(radius) if zonal else np.zeros(5)),
        normals=normals,arms=arms,areas=areas,
        drag_coefficients=np.ascontiguousarray(coefficients[:,0]),
        optical_coefficients=np.ascontiguousarray(coefficients[:,1:4]),
        dipole=np.ascontiguousarray(residual_dipole.dipole_b if residual_dipole else np.zeros(3)),
        drag_force=drag_force_model is not None,
        drag_torque=drag_torque_model is not None,
        **_sentman_fields(drag_force_model, drag_torque_model),
        **atmosphere_fields,
        **space_weather_runtime(
            environment.atmosphere, include_record=has_drag or estimator_needs_drag(satellite.adcs)
        ),
        srp_force=bool(srp_force_model),
        srp_torque=bool(srp_torque_model),
        gravity_gradient=bool(gravity_gradient),
        residual_dipole=bool(residual_dipole),
        third_body=bool(lunisolar),
        magnetic_kind=MAGNETIC_IGRF14
        if type(magnetic).__name__ == "IGRF14"
        else MAGNETIC_CHAOS8
        if type(magnetic).__name__ == "CHAOS8"
        else MAGNETIC_WMM
        if type(magnetic).__name__ == "WMM"
        else MAGNETIC_NONE,
        magnetic_include_static=bool(getattr(magnetic, "include_static", True)),
        ephemeris_path=ephemeris_path(environment.ephemeris, lunisolar, mass),
        wheel_axes=actuators.wheel_axes,
        wheel_inertias=actuators.wheel_inertias,
        inverse_bus_inertia=actuators.inverse_bus_inertia,
        wheel_commands=actuators.wheel_commands,
        wheel_max_momentum=actuators.wheel_max_momentum,
        mtq_axes=actuators.mtq_axes,
        mtq_max_dipole=actuators.mtq_max_dipole,
        dipole_commands=actuators.dipole_commands,
        thruster_axes=actuators.thruster_axes,
        thruster_arms=actuators.thruster_arms,
        thruster_thrust=actuators.thruster_thrust,
        thruster_enabled=actuators.thruster_enabled,
    )


_SINGLE_FORCE_NAMES=("ZonalForceModel","LunisolarForceModel","ProjectedAreaSRPForceModel")
_SINGLE_TORQUE_NAMES=("StaticGravityGradientModel","StaticResidualDipoleModel","ProjectedAreaSRPTorqueModel")
_DRAG_FORCE_NAMES=("ProjectedAreaDragForceModel","SentmanDragForceModel")
_DRAG_TORQUE_NAMES=("ProjectedAreaDragTorqueModel","SentmanDragTorqueModel")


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
