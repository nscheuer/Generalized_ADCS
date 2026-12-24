"""Hardware and fixed magnetic moments assumed by flight software."""

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True, eq=False)
class SatelliteWithDipole:
    """Keep the prediction dipole separate from the plant's magnetic torque."""

    design_satellite: Any
    model_residual_dipole: np.ndarray

    def __eq__(self, other: object) -> bool:
        # See AttitudeState: array fields need np.array_equal for a bool result.
        if not isinstance(other, SatelliteWithDipole):
            return NotImplemented
        return (
            self.design_satellite == other.design_satellite
            and np.array_equal(
                np.asarray(self.model_residual_dipole), np.asarray(other.model_residual_dipole)
            )
        )

    __hash__ = None  # type: ignore[assignment]

    @property
    def geometry(self) -> Any:
        return self.design_satellite.geometry

    @property
    def adcs(self) -> Any:
        return self.design_satellite.adcs


def with_model_dipole(satellite: Any, dipole: Any) -> SatelliteWithDipole:
    """Pair predictor hardware with a fixed body-frame magnetic moment in A m².

    Pass a three-vector or a DynamicsConfig to copy its static residual
    dipole (zero when absent). Supply the result as ``model_satellite`` or
    an individual entry in ``estimator_models``. Only the filter's
    ``disturbance_torques`` setting enables this term.
    """
    if isinstance(satellite, SatelliteWithDipole):
        satellite = satellite.design_satellite
    if hasattr(dipole, "torques"):
        moments = [
            t.dipole_b for t in dipole.torques if type(t).__name__ == "StaticResidualDipoleModel"
        ]
        if len(moments) > 1:
            raise ValueError("expected at most one StaticResidualDipoleModel")
        dipole = moments[0] if moments else np.zeros(3)
    moment = np.array(dipole, dtype=np.float64, copy=True)
    if moment.shape != (3,) or not np.isfinite(moment).all():
        raise ValueError("model residual dipole must be a finite 3-vector")
    return SatelliteWithDipole(satellite, moment)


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


def _predicts_dipole(satellite: Any) -> bool:
    from .validation import predicts_fixed_dipole, run_estimators

    return any(predicts_fixed_dipole(estimator) for estimator in run_estimators(satellite.adcs))


def _fixed_model(design: Any, dynamics: Any, config: Any, model: Any) -> Any:
    """Resolve each member before drawing a plant. Keep unchanged runs cheap."""
    if isinstance(model, str):
        if model != "as_built":
            raise ValueError("expected a satellite model or 'as_built'")
        return model
    if isinstance(model, SatelliteWithDipole):
        hardware = _hardware(model.design_satellite, calibrated=True)
        return with_model_dipole(hardware, model.model_residual_dipole)
    fixed_dipole = _predicts_dipole(design)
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
        if (
            not fixed_dipole
            and not hardware_draw
            and not any(t.bias or any(t.misalignment) for t in design.adcs.thrusters)
        ):
            # Direct simulation already assumes uncalibrated sensors.
            return None
        model = _hardware(design, calibrated=False)
    else:
        if not hasattr(model, "adcs") or not hasattr(model, "geometry"):
            raise TypeError("expected a satellite model or 'as_built'")
        model = _hardware(model, calibrated=True)

    # A custom draw may install a filter that was absent from the design.
    if fixed_dipole or (config is not None and config.custom is not None):
        return with_model_dipole(model, dynamics)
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


def model_arguments(
    models: tuple[Any, ...], plant: Any, dynamics: Any, fleet: bool
) -> dict[str, Any]:
    """Resolve explicit as-built hardware and dipoles after drawing the plant."""
    if all(model is None for model in models):
        return {}

    def resolve(model: Any, sat: Any, dyn: Any) -> Any:
        if not isinstance(model, str):
            return model
        return with_model_dipole(sat, dyn) if _predicts_dipole(sat) else sat

    if fleet:
        return {
            "model_satellites": [
                resolve(model, sat, dyn)
                for model, sat, dyn in zip(models, plant, dynamics, strict=True)
            ]
        }
    return {"model_satellite": resolve(models[0], plant, dynamics)}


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
