"""Hardware assumed by flight software during a Monte Carlo experiment."""

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class _DisturbanceModel:
    """Keep the prediction dipole separate from the plant's magnetic torque."""

    design_satellite: Any
    model_residual_dipole: np.ndarray

    @property
    def geometry(self) -> Any:
        return self.design_satellite.geometry

    @property
    def adcs(self) -> Any:
        return self.design_satellite.adcs


def with_model_dipole(satellite: Any, dipole: Any) -> _DisturbanceModel:
    """Attach a fixed body-frame dipole in A m² to the predictor's hardware."""
    moment = np.array(dipole, dtype=np.float64, copy=True)
    if moment.shape != (3,) or not np.isfinite(moment).all():
        raise ValueError("model residual dipole must be a finite 3-vector")
    return _DisturbanceModel(satellite, moment)


def _nominal_thruster(thruster: Any) -> Any:
    """Use the designed thrust and mounting before bias and angular errors."""
    if not thruster.bias and not any(thruster.misalignment):
        return thruster
    return type(thruster)(
        position=thruster.position,
        orientation=thruster.orientation,
        thrust=thruster.thrust,
        isp=thruster.isp,
        enabled=thruster.enabled,
        name=thruster.name,
    )


def _hardware(satellite: Any, *, calibrated: bool) -> Any:
    """Build only the hardware the controller and filters read, once per design."""
    from .sensor_records import nominal_sensors

    adcs = satellite.adcs
    # Copy only the inputs used for prediction. A calibration may carry
    # unrelated flight code which cannot be sent to Python worker processes.
    sensors = None if calibrated else nominal_sensors(adcs.sensors)
    thrusters = adcs.thrusters if calibrated else [_nominal_thruster(t) for t in adcs.thrusters]
    devices = type(adcs)(
        N=adcs.N,
        sensors=adcs.sensors if sensors is None else sensors,
        reaction_wheels=adcs.reaction_wheels,
        magnetorquers=adcs.magnetorquers,
        thrusters=thrusters,
    )
    return type(satellite)(satellite.geometry, devices)


def _fixed_model(design: Any, dynamics: Any, config: Any, model: Any) -> Any:
    """Resolve each member before drawing a plant. Keep unchanged runs cheap."""
    if isinstance(model, str):
        if model != "as_built":
            raise ValueError("expected a satellite model or 'as_built'")
        return model
    custom = config is not None and config.custom is not None
    if model is None:
        hardware_draw = config is not None and any(
            value is not None
            for value in (
                config.mass,
                config.inertia,
                config.center_of_mass,
                config.cd,
                config.sensor_biases,
                config.residual_dipole,
                config.custom,
            )
        )
        if not hardware_draw and not any(
            t.bias or any(t.misalignment) for t in design.adcs.thrusters
        ):
            # Direct simulation already assumes uncalibrated sensors.
            return None
        model = _hardware(design, calibrated=False)
    else:
        if not hasattr(model, "adcs") or not hasattr(model, "geometry"):
            raise TypeError("expected a satellite model or 'as_built'")
        model = _hardware(model, calibrated=True)

    if custom or (config is not None and config.residual_dipole is not None):
        moment = np.zeros(3)
        for torque in dynamics.torques:
            if type(torque).__name__ == "StaticResidualDipoleModel":
                moment += np.asarray(torque.dipole_b)
        model = with_model_dipole(model, moment)
    return model


def ensemble_models(
    satellites: list[Any],
    dynamics: list[Any],
    configs: list[Any],
    models: Any,
) -> tuple[Any, ...]:
    """Resolve one fixed model per member, with optional perfect calibration."""
    from .validation import normalize_model_satellites

    inputs = (
        [models] * len(satellites)
        if isinstance(models, str)
        else normalize_model_satellites(models, satellites)
    )
    return tuple(
        _fixed_model(satellite, dyn, config, model)
        for satellite, dyn, config, model in zip(satellites, dynamics, configs, inputs, strict=True)
    )


def model_arguments(models: tuple[Any, ...], plant: Any, fleet: bool) -> dict[str, Any]:
    """Resolve the explicit as-built choice only once the plant has been drawn."""
    if all(model is None for model in models):
        return {}
    if fleet:
        return {
            "model_satellites": [
                sat if isinstance(model, str) else model
                for model, sat in zip(models, plant, strict=True)
            ]
        }
    return {"model_satellite": plant if isinstance(models[0], str) else models[0]}


def custom_inputs(satellite: Any, dynamics: Any, state: Any) -> tuple[Any, Any, Any]:
    """Preserve device references and never let a callback edit a previous draw."""
    try:
        return copy.deepcopy((satellite, dynamics, state))
    except TypeError:
        # Some pybind11/PyO3 devices cannot be deep-copied. Use the checked
        # configuration tree in memory only for satellites that need it.
        try:
            plant = copy.deepcopy(satellite)
        except TypeError:
            plant = _copy_native_satellite(satellite)

        forces, torques, initial = copy.deepcopy(
            (list(dynamics.forces), list(dynamics.torques), state)
        )
        return plant, type(dynamics)(forces=forces, torques=torques), initial


def _copy_native_satellite(satellite: Any) -> Any:
    """Copy devices and numeric settings while retaining the live Python laws."""
    from GenADCS.backends.python.hardware.ADCS_subsystem import CustomController, CustomEstimator
    from GenADCS.backends.shared.simulationresult.configuration import satellite_codec

    plant = satellite_codec.decode_satellite(satellite_codec.encode_satellite(satellite))

    # The saved format deliberately omits executable code. Only this in-memory
    # copy has the original kernels at hand. Each run still owns its state.
    def attach(original: Any, copied: Any) -> None:
        if isinstance(original.controller, CustomController):
            copied.controller.kernel = original.controller.kernel
        if isinstance(original.estimator, CustomEstimator):
            copied.estimator.kernel = original.estimator.kernel

    attach(satellite.adcs, plant.adcs)
    machine = satellite.adcs.state_machine
    if machine is not None:
        for src, dst in zip(machine.modes, plant.adcs.state_machine.modes, strict=True):
            attach(src, dst)
    return plant
