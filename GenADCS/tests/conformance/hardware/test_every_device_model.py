"""Give the flight software a model satellite, for every sensor and actuator type.

The spacecraft of ``test_every_device`` gets an ``AttitudeMEKF`` and an
``OrbitEKF``. Its sensors have no misalignment or bias, so a model equal to
the plant is also what the filters assume without one: nothing may change.
(``test_default_sensor_knowledge`` covers sensors that have these errors.)

A model that differs from the plant in one device must change what the
flight software estimates or commands, by an amount worked out by hand, and
leave the physics and the readings alone:

* A sensor whose model noise is 10^12 times larger carries no weight, so the
  estimate equals that of a run with the sensor switched off. No filter reads
  the accelerometer, so its run is unchanged. The orbit filter's first
  covariance is ``1 / (1/100 + 1/R)`` with the model receiver's ``R``.
* A wheel or magnetorquer rated twice as high in the model is commanded past
  the plant's rating, and the plant delivers only its own rating.
* A thruster mounted on the other side in the model flips the torque the
  filter predicts, and not the torque the plant applies.
"""

import dataclasses
from functools import cache
from typing import Any

import numpy as np
import pytest

from GenADCS import OnboardInputs, OrbitEKF, ResultsFormat, Satellite, simulate
from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSMode,
    ADCSStateMachine,
)
from GenADCS.backends.shared.sensor_records import CoarseSun, build_sensor, lower_sensor

from .test_every_device import (
    BACKENDS,
    IDENTITY,
    OUTPUT,
    POSITION,
    SEED,
    SENSORS,
    THRUST,
    Histories,
    _inputs,  # pyright: ignore[reportPrivateUsage] -- the same spacecraft and run as there
    _satellite,  # pyright: ignore[reportPrivateUsage]
)

VELOCITY = np.array([0.0, 5300.0, 5300.0])  # as in test_every_device._inputs
ORBIT_PRIOR = 100.0  # m², the orbit filter's starting position variance
RECEIVER = 4.0  # m², the plant receiver's position variance
DISTRUST = 1e12
ACTUATORS = ("ReactionWheel", "Magnetorquer", "Thruster")
STEP = 0.5  # the solver step of test_every_device, one ADCS tick
INERTIA_Z = 0.03
ESTIMATES = ("estimated_attitude", "estimated_rate", "estimated_position")
TRUTH = ("satellite_attitude", "satellite_rate")
GROUP = {"ReactionWheel": "reaction_wheels", "Magnetorquer": "magnetorquers"}
GROUP.update(Thruster="thrusters")


def _build(
    case: str = "", *, off: tuple[str, ...] = (), thruster_filter: bool = False
) -> Satellite:
    """The spacecraft with filters, with ``off`` device classes switched off by the mode.

    ``case`` is the device the model changes: a sensor is trusted 10^12 times
    less, the first wheel or magnetorquer has twice the rating and the
    thruster moves from +0.1 m to -0.1 m on x.
    """
    satellite = _satellite()
    adcs = satellite.adcs
    disturbances = ("thruster",) if thruster_filter else ()
    adcs.estimator = AttitudeMEKF(
        IDENTITY,
        np.zeros(3),
        np.diag([1e-2] * 3 + [1e-4] * 3),
        0.0 if thruster_filter else 1e-8,
        disturbance_torques=disturbances,
    )
    adcs.orbit_estimator = OrbitEKF(POSITION, VELOCITY, ORBIT_PRIOR * np.eye(6), np.zeros((6, 6)))
    assert adcs.state_machine is not None
    run = adcs.state_machine.modes[0]
    sensors: dict[object, bool] = {name: False for name in off if name in SENSORS}
    actuators: dict[object, bool] = {name: False for name in off if name in ACTUATORS}
    mode = ADCSMode(
        "run", goal=run.goal, controller=run.controller, sensors=sensors, actuators=actuators
    )
    adcs.state_machine = ADCSStateMachine(initial=mode.name, modes=[mode])
    if case in SENSORS:
        adcs.sensors = [
            _distrusted(sensor) if type(sensor).__name__ == case else sensor
            for sensor in adcs.sensors
        ]
    elif case:
        devices = list(getattr(adcs, GROUP[case]))
        first = devices[0]
        if case == "Thruster":
            devices[0] = dataclasses.replace(first, position=(-0.1, 0.0, 0.0))
        else:
            rating = "max_torque" if case == "ReactionWheel" else "max_dipole"
            devices[0] = dataclasses.replace(first, **{rating: 2.0 * getattr(first, rating)})
        setattr(adcs, GROUP[case], devices)
    return satellite


def _distrusted(sensor: Any) -> Any:
    record = lower_sensor(sensor, 0)
    if isinstance(record, CoarseSun):
        return build_sensor(
            type(sensor), record._replace(noise_variance=DISTRUST * record.noise_variance)
        )
    noise = DISTRUST * np.array(record.noise)
    rows = tuple(tuple(float(value) for value in row) for row in noise)
    return build_sensor(type(sensor), record._replace(noise=rows))


def _format() -> ResultsFormat:
    fields = (*OUTPUT.values(), *ESTIMATES, *TRUTH, "estimated_orbit_covariance")
    return ResultsFormat(
        N=1,
        commanded_wheel_torque=True,
        commanded_magnetic_dipole=True,
        **dict.fromkeys(fields, True),
    )


def _simulate(backend: str, satellite: Satellite, model: Satellite | None) -> Histories:
    result = simulate(
        *_inputs(satellite),
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
        backend=backend,
        resultsformat=_format(),
        seed=SEED,
        model_satellite=model,
    )
    return result.satellites["sat_000"].fields


@cache
def _run(
    backend: str, model: str | None, off: tuple[str, ...] = (), thruster_filter: bool = False
) -> Histories:
    """``model`` is None (no model), "" (a model equal to the plant) or the device it changes."""
    plant = _build(off=off, thruster_filter=thruster_filter)
    if model is None:
        return _simulate(backend, plant, None)
    return _simulate(backend, plant, _build(model, off=off, thruster_filter=thruster_filter))


def _quiet(backend: str, model: str | None, off: str = "") -> Histories:
    """No actuator acts, so the motion cannot depend on what the software decides."""
    return _run(backend, model, (*ACTUATORS, *((off,) if off else ())))


def _thruster(backend: str, model: str | None) -> Histories:
    """Every sensor off and the filter predicting thruster torque: pure prediction."""
    return _run(backend, model, SENSORS, thruster_filter=True)


every_backend = pytest.mark.parametrize("backend", BACKENDS)


@every_backend
@pytest.mark.parametrize("device", OUTPUT)
def test_an_equal_model_changes_nothing(device: str, backend: str) -> None:
    plain, equal = _run(backend, None), _run(backend, "")
    for field in (
        OUTPUT[device],
        *ESTIMATES,
        "commanded_wheel_torque",
        "commanded_magnetic_dipole",
    ):
        np.testing.assert_array_equal(equal[field], plain[field], err_msg=field)


@every_backend
@pytest.mark.parametrize("sensor", SENSORS)
def test_a_distrusted_sensor_is_ignored_onboard_only(sensor: str, backend: str) -> None:
    plain, distrusted, off = (
        _quiet(backend, None),
        _quiet(backend, sensor),
        _quiet(backend, None, sensor),
    )
    # The plant samples its own sensors, whatever the model says about them.
    for field in (*(OUTPUT[name] for name in SENSORS), *TRUTH):
        np.testing.assert_array_equal(distrusted[field], plain[field], err_msg=field)
    for field in ESTIMATES:
        weight = float(np.max(np.abs(plain[field] - off[field])))
        if sensor == "Accelerometer":
            assert weight == 0.0, field
        elif field != "estimated_position" or sensor == "GNSS":
            assert weight > 1e-8, field  # the sensor matters to this estimate
        # A rounding floor: a sensor with a small effect (GNSS on the rate) can
        # differ from the switched-off run by rounding alone, e.g. Rust on x86.
        scale = float(np.max(np.abs(off[field])))
        np.testing.assert_allclose(
            distrusted[field], off[field], rtol=0, atol=1e-6 * weight + 1e-10 * scale, err_msg=field
        )
    receiver = RECEIVER * (DISTRUST if sensor == "GNSS" else 1.0)
    covariance = distrusted["estimated_orbit_covariance"][0].reshape(6, 6)
    expected = 1.0 / (1.0 / ORBIT_PRIOR + 1.0 / receiver)
    np.testing.assert_allclose(np.diag(covariance)[:3], expected, rtol=1e-12)


@every_backend
@pytest.mark.parametrize(
    ("device", "commanded", "delivered", "rating"),
    [
        ("ReactionWheel", "commanded_wheel_torque", "reaction_wheel_torque", 1e-3),
        ("Magnetorquer", "commanded_magnetic_dipole", "magnetorquer_torque", 0.2),
    ],
)
def test_the_plant_delivers_only_its_rating(
    device: str, commanded: str, delivered: str, rating: float, backend: str
) -> None:
    """The first device saturates at the plant's rating; the model's is twice as high."""
    plain, model = _run(backend, None), _run(backend, device)
    np.testing.assert_allclose(plain[commanded][0, 0], -rating, rtol=1e-12)
    request = model[commanded][0, 0]
    assert -2.0 * rating * (1.0 + 1e-12) <= request < -rating * (1.0 + 1e-6)
    if device == "Magnetorquer":
        np.testing.assert_allclose(request, -2.0 * rating, rtol=1e-12)
    # The plant clips the request to its own rating: the first torque is the same.
    np.testing.assert_array_equal(model[delivered][0], plain[delivered][0])
    if device == "ReactionWheel":
        np.testing.assert_array_equal(model[commanded][0, 1:], plain[commanded][0, 1:])
        np.testing.assert_array_equal(model["satellite_rate"][:2], plain["satellite_rate"][:2])


@every_backend
def test_the_filter_predicts_with_the_model_thruster(backend: str) -> None:
    plain, model = _thruster(backend, None), _thruster(backend, "Thruster")
    np.testing.assert_array_equal(model["thruster_torque"], plain["thruster_torque"])
    np.testing.assert_allclose(plain["thruster_torque"], [[0.0, 0.0, 0.1 * THRUST]] * 5, atol=1e-18)
    np.testing.assert_array_equal(model["satellite_rate"][:2], plain["satellite_rate"][:2])
    # Over the first tick the predicted torque about z goes from +0.1 F to -0.1 F.
    change = model["estimated_rate"][1, 2] - plain["estimated_rate"][1, 2]
    np.testing.assert_allclose(change, STEP * -0.2 * THRUST / INERTIA_Z, rtol=2e-3)


@every_backend
@pytest.mark.parametrize("device", OUTPUT)
def test_the_model_must_list_every_device(device: str, backend: str) -> None:
    plant, model = _build(), _build()
    group = "sensors" if device in SENSORS else GROUP[device]
    devices = list(getattr(model.adcs, group))
    setattr(
        model.adcs,
        group,
        devices[:-1] if group != "sensors" else [d for d in devices if type(d).__name__ != device],
    )
    message = f"model_satellite has {len(devices) - 1} {group}; the satellite has {len(devices)}"
    with pytest.raises(ValueError, match=message):
        _simulate(backend, plant, model)


CASES = ("equal", *SENSORS, *ACTUATORS)


def _case(case: str, backend: str) -> Histories:
    if case in SENSORS:
        return _quiet(backend, case)
    if case == "Thruster":
        return _thruster(backend, case)
    return _run(backend, "" if case == "equal" else case)


@pytest.mark.parametrize("backend", ("C", "Rust"))
@pytest.mark.parametrize("case", CASES)
def test_backends_agree_with_a_model(case: str, backend: str) -> None:
    expected, actual = _case(case, "Python"), _case(case, backend)
    fields = (*OUTPUT.values(), *ESTIMATES, "commanded_wheel_torque", "commanded_magnetic_dipole")
    for field in fields:
        finite = np.isfinite(expected[field])
        scale = float(np.max(np.abs(expected[field][finite]), initial=0.0))
        np.testing.assert_array_equal(np.isfinite(actual[field]), finite, err_msg=field)
        np.testing.assert_allclose(
            actual[field][finite], expected[field][finite], rtol=0, atol=1e-9 * scale, err_msg=field
        )
