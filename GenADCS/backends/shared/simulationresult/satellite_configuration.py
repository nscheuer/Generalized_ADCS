"""Portable snapshots of the hardware configuration used by a simulation."""

import base64
import pickle
from dataclasses import replace

import numpy as np


def _values(value):
    return np.asarray(value, dtype=float).tolist()


def _to_py_goal(goal):
    if goal is None:
        return None
    from GenADCS.backends.python.hardware.ADCS_subsystem import goals as py_goals
    name = type(goal).__name__
    if name in (
        "NadirGoal",
        "ZenithGoal",
        "AlongTrackGoal",
        "CrossTrackGoal",
        "VelocityGoal",
        "BFieldGoal",
        "AntiBFieldGoal",
        "PerpBFieldGoal",
    ):
        return getattr(py_goals, name)(
            boresight=getattr(goal, "_boresight", None),
            constrain_roll=getattr(goal, "constrain_roll", False),
        )
    if name == "SunGoal":
        return py_goals.SunGoal(
            boresight=getattr(goal, "_boresight", None),
            constrain_roll=getattr(goal, "constrain_roll", False),
            roll_reference=getattr(goal, "roll_reference", "along_track"),
        )
    if name == "NoGoal":
        return py_goals.NoGoal()
    if name == "CoordinateGoal":
        return py_goals.CoordinateGoal(
            goal.lat_deg, goal.lon_deg, goal.alt_km, getattr(goal, "_boresight", None)
        )
    if name == "CoordinateFMCGoal":
        return py_goals.CoordinateFMCGoal(
            goal.lat_deg,
            goal.lon_deg,
            goal.alt_km,
            goal.fmc_level,
            goal.max_off_nadir_deg,
        )
    if name == "QuaternionGoal":
        return py_goals.QuaternionGoal(goal.quaternion, getattr(goal, "rate", None))
    if name == "VectorGoal":
        return py_goals.VectorGoal(
            goal.inertial_vector,
            goal.body_axis,
            inertial_roll=goal.inertial_roll,
            body_roll=goal.body_roll,
            constrain_roll=getattr(goal, "constrain_roll", False),
        )
    if name == "TwoVectorGoal":
        return py_goals.TwoVectorGoal(
            [goal.inertial_first, goal.inertial_second],
            [goal.body_first, goal.body_second],
        )
    if name == "AngularRateGoal":
        return py_goals.AngularRateGoal(goal.rate)
    return py_goals.NoGoal()


def _adcs_mode_metadata(adcs_sm, backend):
    """Retain modes for plots and the viewer without serializing user code."""
    if backend != "Python":
        return _to_py_adcs_sm(adcs_sm)

    from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import (
        CustomController,
        NoController,
    )

    # Local functions and their captured resources need not be pickleable.
    # Only change the metadata copy, never the user's live controllers.
    if not any(isinstance(m.controller, CustomController) for m in adcs_sm.modes):
        return adcs_sm
    modes = [
        replace(mode, controller=NoController())
        if isinstance(mode.controller, CustomController)
        else mode
        for mode in adcs_sm.modes
    ]
    return replace(adcs_sm, modes=modes)


def _to_py_adcs_sm(adcs_sm):
    from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import ADCSMode, ADCSStateMachine
    modes = [
        ADCSMode(
            name=m.name,
            goal=_to_py_goal(getattr(m, "goal", None)),
            sensors=dict(getattr(m, "sensors", None) or {}),
            actuators=dict(getattr(m, "actuators", None) or {}),
        )
        for m in adcs_sm.modes
    ]
    tl = []
    for t, item in (getattr(adcs_sm, "timeline", None) or ()):
        tl.append((float(t), item if isinstance(item, str) else _to_py_goal(item)))
    return ADCSStateMachine(initial=adcs_sm.initial, modes=modes, timeline=tl)


def _to_py_obc_mode(m):
    from GenADCS.backends.python.hardware.OBC_subsystem.state_machine import Mode
    subs = [_to_py_obc_mode(s) for s in (getattr(m, "submodes", None) or ())]
    raw_b = getattr(m, "bindings", None) or {}
    bindings = {}
    if "adcs" in raw_b and raw_b["adcs"] is not None:
        adcs_b = raw_b["adcs"]
        if isinstance(adcs_b, str):
            bindings["adcs"] = adcs_b
        elif isinstance(adcs_b, tuple) and len(adcs_b) == 2:
            bindings["adcs"] = (adcs_b[0], _to_py_goal(adcs_b[1]))
        else:
            bindings["adcs"] = _to_py_goal(adcs_b)
    if "sensors" in raw_b and raw_b["sensors"] is not None:
        bindings["sensors"] = dict(raw_b["sensors"])
    if "actuators" in raw_b and raw_b["actuators"] is not None:
        bindings["actuators"] = dict(raw_b["actuators"])
    return Mode(
        name=m.name,
        submodes=subs,
        initial_submode=getattr(m, "initial_submode", None),
        duration=getattr(m, "duration", None),
        auto_target=getattr(m, "auto_target", None),
        bindings=bindings,
    )


_THRESHOLD_TRIGGERS = (
    "RateBelow", "RateAbove", "ACEBelow", "ACEAbove", "WheelAbove", "WheelBelow",
    "CovarianceAbove", "CovarianceBelow", "RateErrorBelow", "RateErrorAbove",
)


def _to_py_trigger(trig):
    """Rebuild one OBC trigger (of any backend) as the Python class of the same name."""
    from GenADCS.backends.python.hardware.OBC_subsystem import state_machine as py_sm

    tname = type(trig).__name__
    if tname == "Telecommand":
        return py_sm.Telecommand(
            trig.command,
            _to_py_goal(getattr(trig, "goal", None)),
            dict(trig.sensors) if getattr(trig, "sensors", None) else None,
            dict(trig.actuators) if getattr(trig, "actuators", None) else None,
        )
    if tname == "InFOV":
        return py_sm.InFOV(
            trig.lat, trig.lon, trig.alt, trig.max_off_nadir_deg,
            trig.negate, _to_py_goal(getattr(trig, "goal", None)),
        )
    if tname == "Completion":
        return py_sm.Completion()
    if tname == "After":
        return py_sm.After(trig.duration)
    if tname == "FDIRTriggered":
        return py_sm.FDIRTriggered(getattr(trig, "monitor", None))
    if tname in ("And", "Or"):
        return getattr(py_sm, tname)(tuple(_to_py_trigger(t) for t in trig.triggers))
    if tname == "Not":
        return py_sm.Not(_to_py_trigger(trig.trigger))
    if tname in _THRESHOLD_TRIGGERS:
        return getattr(py_sm, tname)(float(trig.threshold))
    if tname in ("InEclipse", "EstimatorValid"):
        return getattr(py_sm, tname)(bool(trig.negate))
    if tname == "HoldFor":
        return py_sm.HoldFor(_to_py_trigger(trig.trigger), float(trig.duration))
    if tname == "MissionTimeAfter":
        return py_sm.MissionTimeAfter(float(trig.time_s))
    if tname == "GroundStationElevationAbove":
        return py_sm.GroundStationElevationAbove(
            trig.lat, trig.lon, trig.alt, trig.min_el_deg, trig.negate,
        )
    if tname == "SunAngleBelow":
        return py_sm.SunAngleBelow(tuple(float(x) for x in trig.boresight), float(trig.max_deg))
    if tname == "SunAngleAbove":
        return py_sm.SunAngleAbove(tuple(float(x) for x in trig.boresight), float(trig.min_deg))
    if tname in ("AltitudeBelow", "AltitudeAbove"):
        return getattr(py_sm, tname)(float(trig.alt_m))
    if tname in ("WheelSaturationBelow", "WheelSaturationAbove"):
        return getattr(py_sm, tname)(float(trig.fraction))
    raise TypeError(f"cannot record OBC trigger {tname!r} in the satellite configuration")


def _to_py_obc(obc):
    from GenADCS.backends.python.hardware.OBC_subsystem.fdir import (
        ACEMonitor, AngularRateMonitor, CovarianceMonitor, FDIR,
        WheelSaturationMonitor,
    )
    from GenADCS.backends.python.hardware.OBC_subsystem.obc_subsystem import OBCSubsystem
    from GenADCS.backends.python.hardware.OBC_subsystem.state_machine import (
        StateMachine, Transition,
    )

    def _conv_tl(raw_tl):
        out = []
        for entry in (raw_tl or ()):
            if len(entry) >= 3 and entry[2] is not None:
                out.append((float(entry[0]), entry[1], _to_py_goal(entry[2])))
            else:
                out.append((float(entry[0]), entry[1]))
        return out

    sm = getattr(obc, "state_machine", None)
    py_sm = None
    if sm is not None:
        modes = [_to_py_obc_mode(m) for m in sm.modes]
        # Every trigger kind is recorded (condition transitions included), so
        # to_satellite() rebuilds the machine that ran.
        transitions = [
            Transition(tr.source, tr.target, _to_py_trigger(tr.trigger), tr.priority)
            for tr in sm.transitions
        ]
        py_sm = StateMachine(
            initial=sm.initial, modes=modes, transitions=transitions,
            timeline=_conv_tl(getattr(sm, "timeline", None)),
        )

    fdir = getattr(obc, "fdir", None)
    py_fdir = None
    if fdir is not None:
        mons = []
        for m in fdir.monitors:
            mname = type(m).__name__
            target = getattr(m, "target_mode", None)
            if mname == "AngularRateMonitor":
                mons.append(AngularRateMonitor(m.max_rate, m.name, target))
            elif mname == "WheelSaturationMonitor":
                mons.append(WheelSaturationMonitor(m.max_fraction, m.name, target))
            elif mname == "ACEMonitor":
                mons.append(
                    ACEMonitor(
                        m.max_ace,
                        m.name,
                        target,
                        getattr(m, "duration", 0.0),
                        getattr(m, "modes", None),
                    )
                )
            elif mname == "CovarianceMonitor":
                mons.append(CovarianceMonitor(m.max_trace, m.name, target))
            else:
                raise ValueError(f"unsupported FDIR monitor: {mname}")
        py_fdir = FDIR(mons, fdir.safe_mode)

    return OBCSubsystem(
        state_machine=py_sm, fdir=py_fdir, N=int(getattr(obc, "N", 1)),
        timeline=_conv_tl(getattr(obc, "timeline", None)),
    )


def _packed(value):
    return base64.b64encode(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)).decode("ascii")


def _unpacked(value):
    return pickle.loads(base64.b64decode(value))


_CPP_SENSOR_ARGS = {
    "Gyroscope": ("position", "orientation", "misalignment", "saturation_value", "noise", "bias"),
    "Magnetometer": ("position", "orientation", "misalignment", "saturation_value", "noise", "bias"),
    "Accelerometer": ("position", "orientation", "misalignment", "saturation_value", "noise", "bias"),
    "CoarseSunSensor": ("position", "orientation", "misalignment", "normal", "sensitivity",
                        "saturation_value", "noise_variance", "bias", "fov_half_angle"),
    "FineSunSensor": ("position", "orientation", "misalignment", "noise", "bias", "fov_half_angles"),
    "FineEarthSensor": ("position", "orientation", "misalignment", "noise", "bias", "fov_half_angles"),
    "GNSS": ("noise", "bias"),
    "AutonomousStarTracker": ("position", "orientation", "misalignment", "saturation_value", "noise", "bias", "fov_half_angle"),
}


def _star_catalogue_config(catalogue):
    """A catalogue as its bundled source, or as arrays when it is custom."""
    source = getattr(catalogue, "source", None)
    if source is not None:
        return dict(source)
    return {"kind": "arrays", "directions": _values(catalogue.directions),
            "vmag": _values(catalogue.vmag), "ids": _values(catalogue.ids)}


def _star_catalogue_from_config(config, backend_name):
    environment = __import__(f"GenADCS.backends.{backend_name}.environment", fromlist=["StarCatalogue"])
    if config["kind"] == "default":
        return environment.StarCatalogue.default()
    if config["kind"] == "bright_star":
        return environment.StarCatalogue.bright_star(config["max_vmag"])
    return environment.StarCatalogue(config["directions"], config["vmag"], config["ids"])


def _star_gate_kwargs(sensor):
    """Non-default star-tracker gates; empty for trackers that use none."""
    min_stars = int(getattr(sensor, "min_stars", 0))
    moon = float(getattr(sensor, "moon_exclusion_half_angle", 0.0))
    if min_stars == 0 and moon == 0.0:
        return {}
    kwargs = {"min_stars": min_stars,
              "star_fov_half_angle": float(sensor.star_fov_half_angle),
              "moon_exclusion_half_angle": moon}
    if min_stars > 0 and not sensor.use_environment_catalogue:
        kwargs["star_catalogue"] = _star_catalogue_config(sensor.star_catalogue)
    return kwargs


def _cpp_sensor_config(sensor):
    kind = type(sensor).__name__
    if kind not in _CPP_SENSOR_ARGS:
        raise TypeError(f"unsupported C++ sensor: {kind}")
    args = [_values(getattr(sensor, name)) for name in _CPP_SENSOR_ARGS[kind]]
    if kind == "AutonomousStarTracker":
        args.extend([bool(sensor.estimate_bias), float(sensor.earth_limb_margin)])
    config = {"type": kind,
              "args": args,
              "enabled": bool(sensor.enabled),
              "estimate_bias": bool(getattr(sensor, "estimate_bias", False)),
              "seed": int(getattr(sensor, "seed", 0))}
    # Coarse Sun sensor earthshine, saved only when on so plain configs are unchanged.
    if kind == "CoarseSunSensor" and float(getattr(sensor, "albedo", 0.0)) > 0.0:
        config["albedo"] = float(sensor.albedo)
        config["earth_radius"] = float(sensor.earth_radius)
    if kind == "AutonomousStarTracker" and (gates := _star_gate_kwargs(sensor)):
        config["kwargs"] = gates
    return config


def _estimator_snapshot(estimator, backend):
    if estimator is None:
        return None
    if backend == "Rust":
        return {"type": type(estimator).__name__, "args": [_values(getattr(estimator, name))
                for name in ("quaternion", "rate", "covariance", "acceleration_psd")],
                "record": list(estimator.record)}
    from GenADCS.backends.python.hardware import CustomEstimator

    if isinstance(estimator, CustomEstimator):
        # Do not pickle the user's function, its closures or external resources.
        return {
            "type": "CustomEstimator",
            "quaternion": _values(estimator.quaternion),
            "rate": _values(estimator.rate),
            "covariance": _values(estimator.covariance),
            "params": _values(estimator.params),
            "state_size": estimator.state_size,
            "validate_covariance": estimator.validate_covariance,
            "record": sorted(estimator.record),
        }
    return _packed(estimator)


def from_satellite(satellite, backend=None, environment=None):
    """Capture hardware data once, independently of sampled state vectors."""
    geometry = satellite.geometry
    adcs = satellite.adcs
    config = {
        "geometry": {
            "mass": float(geometry.mass),
            "inertia": _values(geometry.inertia),
            "center_of_mass": _values(geometry.center_of_mass),
            "panels": [
                {name: _values(getattr(panel, name)) if name in ("position", "orientation", "dimensions")
                 else float(getattr(panel, name))
                 for name in ("position", "orientation", "dimensions", "eta_s", "eta_d", "eta_a", "cd")}
                for panel in geometry.panels
            ],
        },
        "reaction_wheels": [
            ({"legacy_rw": _packed(wheel), "rotational_inertia": float(wheel.J)}
             if hasattr(wheel, "J") else
             {**{name: _values(getattr(wheel, name)) for name in ("position", "orientation", "misalignment")},
              **{name: float(getattr(wheel, name)) for name in ("rotational_inertia", "max_torque", "max_momentum", "noise", "bias")}})
            for wheel in adcs.reaction_wheels
        ],
        "magnetorquers": [
            {**{name: _values(getattr(device, name)) for name in ("position", "orientation", "misalignment")},
             **{name: float(getattr(device, name)) for name in ("max_dipole", "noise", "bias")}}
            for device in adcs.magnetorquers
        ],
        "thrusters": [
            {**{name: _values(getattr(device, name)) for name in ("position", "orientation", "misalignment")},
             **{name: float(getattr(device, name)) for name in ("thrust", "isp", "noise", "bias")},
             "enabled": bool(getattr(device, "enabled", True)),
             "name": getattr(device, "name", None)}
            for device in (getattr(adcs, "thrusters", None) or ())
        ],
        "adcs_N": int(getattr(adcs, "N", 1)),
        "sensors": ([_cpp_sensor_config(sensor) for sensor in adcs.sensors]
                    if backend in ("C", "Rust") or type(satellite).__module__.startswith("GenADCS.backends.cpp")
                    else _packed(adcs.sensors) if getattr(adcs, "sensors", None) else None),
        "estimator": _estimator_snapshot(getattr(adcs, "estimator", None), backend),
        "state_machine": _packed(satellite.state_machine) if satellite.state_machine is not None else None,
        "adcs_state_machine": (
            _packed(_adcs_mode_metadata(adcs.state_machine, backend))
            if getattr(adcs, "state_machine", None) is not None
            else None
        ),
        "obc": (
            _packed(satellite.obc if backend == "Python" else _to_py_obc(satellite.obc))
            if getattr(satellite, "obc", None) is not None
            else None
        ),
    }
    # The viewer rebuilds satellite hardware without the original environment.
    stars = getattr(environment, "star_catalogue", None)
    if stars is not None and any(
        getattr(sensor, "use_environment_catalogue", False) for sensor in adcs.sensors
    ):
        config["environment_star_catalogue"] = _star_catalogue_config(stars)
    return config


def to_satellite(config, backend):
    """Rebuild the corresponding backend's satellite from saved hardware data."""
    backend_name = {"Python": "python", "Rust": "rust", "C": "cpp"}[backend]
    hardware = __import__(f"GenADCS.backends.{backend_name}.hardware", fromlist=["Satellite"])
    geometry_data = config["geometry"]
    panels = [hardware.SatellitePanel(**panel) for panel in geometry_data["panels"]]
    geometry = hardware.SatelliteGeometry(
        geometry_data["mass"], np.asarray(geometry_data["inertia"], dtype=float),
        panels, geometry_data["center_of_mass"])
    wheels = [(_unpacked(wheel["legacy_rw"]) if "legacy_rw" in wheel else
              hardware.ReactionWheel(
                  wheel["position"], wheel["orientation"], wheel["rotational_inertia"],
                  wheel["max_torque"], wheel["max_momentum"], wheel["misalignment"],
                  wheel.get("noise", 0.0), wheel.get("bias", 0.0))) for wheel in config["reaction_wheels"]]
    magnetorquers = [hardware.Magnetorquer(
        device["position"], device["orientation"], device["max_dipole"],
        device["misalignment"], device.get("noise", 0.0), device.get("bias", 0.0))
        for device in config["magnetorquers"]]
    if hasattr(hardware, "Thruster"):
        thrusters = [hardware.Thruster(
            device["position"], device["orientation"], device["thrust"],
            device["isp"], device["misalignment"], device.get("noise", 0.0),
            device.get("bias", 0.0), device.get("enabled", True), device.get("name"))
            for device in config.get("thrusters", [])]
        adcs = hardware.ADCSSubsystem(wheels, magnetorquers, thrusters)
    else:
        adcs = hardware.ADCSSubsystem(wheels, magnetorquers)
    stars = config.get("environment_star_catalogue")
    catalogue = _star_catalogue_from_config(stars, backend_name) if stars is not None else None
    if backend in ("C", "Rust"):
        adcs.N = config.get("adcs_N", 1)
        sensors = []
        for entry in config.get("sensors") or []:
            sensor_module = __import__(f"GenADCS.backends.{backend_name}.hardware.ADCS_subsystem.sensors", fromlist=[entry["type"]])
            kwargs = dict(entry.get("kwargs", {}))
            if "star_catalogue" in kwargs:
                kwargs["star_catalogue"] = _star_catalogue_from_config(kwargs["star_catalogue"], backend_name)
            elif kwargs.get("min_stars", 0) > 0:
                kwargs["star_catalogue"] = catalogue
            sensor = getattr(sensor_module, entry["type"])(*entry["args"], **kwargs)
            sensor.enabled = entry["enabled"]
            if "estimate_bias" in entry:
                sensor.estimate_bias = entry["estimate_bias"]
            if "albedo" in entry:
                sensor.earth_radius = entry["earth_radius"]
                sensor.albedo = entry["albedo"]
            if backend == "C":
                sensor.seed = entry["seed"]
            sensors.append(sensor)
        adcs.sensors = sensors
    if backend == "Rust" and config.get("estimator"):
        entry = config["estimator"]
        if entry.get("type", "AttitudeMEKF") == "AttitudeMEKF":
            from GenADCS.backends.rust.hardware.ADCS_subsystem import AttitudeMEKF
            adcs.estimator = AttitudeMEKF(*entry["args"], record=entry["record"])
    if backend == "Python":
        adcs.N = config.get("adcs_N", 1)
        adcs.sensors = _unpacked(config["sensors"]) if config.get("sensors") else []
        if catalogue is not None:
            for sensor in adcs.sensors:
                if getattr(sensor, "use_environment_catalogue", False):
                    sensor.star_catalogue = catalogue
        entry = config.get("estimator")
        if isinstance(entry, dict) and entry.get("type") == "CustomEstimator":
            from GenADCS.backends.python.hardware import CustomEstimator

            # A missing estimator would silently switch controller feedback to truth.
            adcs.estimator = CustomEstimator(
                CustomEstimator._detached_kernel, entry["quaternion"], entry["rate"], entry["covariance"],
                params=entry["params"], state_size=entry["state_size"], record=entry["record"],
                validate_covariance=entry.get("validate_covariance", True),
            )
        else:
            adcs.estimator = _unpacked(entry) if entry else None
    state_machine = (_unpacked(config["state_machine"])
                     if config["state_machine"] is not None else None)
    kwargs = {}
    if state_machine is not None:
        kwargs["state_machine"] = state_machine
    if config.get("obc") is not None:
        kwargs["obc"] = _unpacked(config["obc"])
    return hardware.Satellite(geometry, adcs, **kwargs)
