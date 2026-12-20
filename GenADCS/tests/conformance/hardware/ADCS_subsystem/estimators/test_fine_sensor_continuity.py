"""A fine Sun/Earth sensor update is continuous across the rear-hemisphere cut of ``atan2``.

``AttitudeBatchedUKF``, ``AugmentedAttitudeUKF``, ``AugmentedAttitudeSRUKF``,
``AttitudeSequentialUKF`` and ``AttitudeSequentialSRUKF`` on Python, C++ and
Rust. The prior is wide (variance 1 or 0.16 rad^2 per axis), so sigma points
turn the target behind the sensor, where the two angles ``atan2(x, z)`` and
``atan2(y, z)`` jump by 360 degrees across the plane x = 0 (or y = 0). The
filters take a circular mean in a local chart about the central prediction.
At a cancellation or a sensor pole they limit its shift towards the centre.
They keep the measured residual wrapped about the prediction. At an
antipodal sigma angle they average the two branches of its deviation
and retain their second moment.

Expected values come from closed forms written out here, never from a
GenADCS filter:

* the estimate is exactly right and the reference direction is on the
  boresight: the prior is symmetric about it, so the sigma points come in
  pairs ``+-c e`` whose angles are opposite, the weighted sum of their sines
  is zero. A negative weighted cosine would select the antipode. The local
  prediction stays at the reading for either sign, so the correction is zero.
* the reference direction is a few nanoradians off the boresight and the
  reading matches it: the circular mean of the sigma-point angles is within a
  few offsets of the reading, so the correction must go to zero with the
  offset (``300 * offset`` is a safe bound used here). The comparison it
  replaces moved the attitude by up to 15 degrees for an offset of 1e-12 rad,
  with a sign that followed the offset.
* a sigma point that turns the target onto a projection pole, where both
  arguments of one ``atan2`` vanish: the posterior must not follow the sign
  of a nanoradian offset and must change by at most 1 degree per 0.004 rad
  of offset. The augmented filters used to jump 15.3 degrees.
* a tight prior and a reading a small angle off the prediction: the linear
  Kalman update, ``d = delta * P / (P + R)`` about the axis perpendicular to
  both the boresight and the offset.
* a sensor held fixed against a known rotation, run through ``simulate``: the
  attitude error at the first update may not be more than the reading noise
  makes it.
"""

from importlib import import_module
from itertools import pairwise
from typing import Any, cast

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.environment import Environment as PythonEnvironment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    AttitudeBatchedUKF,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    FineEarthSensor,
    FineSunSensor,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
FILTERS = (
    "batched_ukf",
    "augmented_ukf",
    "augmented_srukf",
    "sequential_ukf",
    "sequential_srukf",
)
FOV = np.deg2rad([60.0, 60.0])
PSD = np.eye(3) * 1e-12
NOISE_VARIANCE = 1e-12
SIMULATE_BACKENDS = {"python": "Python", "cpp": "C", "rust": "Rust"}


def _backend_name(adcs_api: Any) -> str:
    return adcs_api.__name__.split(".")[2]


def _step(
    adcs_api: Any, filter_name: str, reference: np.ndarray, noise: float, bias: Any, **options: Any
) -> Any:
    """``step(q, w, p, dt, reading) -> (q, w, p)`` for one fine Sun sensor on the boresight.

    ``options`` are extra keyword arguments of the sequential and augmented steps.
    """
    name = _backend_name(adcs_api)
    base = f"{adcs_api.__name__}.estimator.attitude_estimator"
    bias = np.asarray(bias, float)
    if name == "cpp":
        native = import_module(f"{base}._attitude_estimator")
        sensor = native.Sensor()
        sensor.code = 4
        sensor.offset = 0
        sensor.bias = np.array([bias[0], bias[1], 0.0])
        sensor.noise_cholesky = np.eye(3) * np.sqrt(noise)
        sensor.fov = FOV
        sensor.reference = reference
        sensors: Any = [sensor]
        kwargs: dict[str, Any] = {}
    else:
        python_sensors = [
            FineSunSensor(np.zeros(3), IDENTITY, IDENTITY, np.eye(2) * noise, bias, FOV)
        ]
        sensors = prepare_sensors(
            cast(list[Sensor], python_sensors),
            PythonEnvironment(ephemeris=cast(EphemerisModel, object())),
        )
        kwargs = {"references": np.array([np.zeros(3), reference, reference])}
    module = import_module(base)

    if filter_name in ("augmented_ukf", "augmented_srukf"):
        cls = adcs_api.AugmentedAttitudeUKF if filter_name == "augmented_ukf" else adcs_api.AugmentedAttitudeSRUKF
        kernel = module.step_augmented_ukf if filter_name == "augmented_ukf" else module.step_augmented_srukf
        builder = cls(IDENTITY, np.zeros(3), np.eye(6), 1e-12)
        config_sensors = (
            [FineSunSensor(np.zeros(3), IDENTITY, IDENTITY, np.eye(2) * noise, bias, FOV)]
            if name != "cpp"
            else sensors
        )
        aug_state, aug_psd, aug_meta, bias_map, inertia = builder.build_augmented_config(
            sensors=config_sensors
        )
        assert aug_state.size == 0
        kwargs = {**kwargs, **options}

        def augmented(q: Any, w: Any, p: Any, dt: float, reading: Any) -> Any:
            q1, w1, _, p1 = kernel(
                q, w, aug_state, p, PSD, aug_psd, aug_meta, bias_map, inertia,
                np.zeros(3), np.zeros(3), dt, reading, sensors, **kwargs,
            )
            return q1, w1, p1

        return augmented

    if filter_name == "batched_ukf":
        if name == "python":
            kernel = import_module(f"{base}.attitude_batched_ukf").step
        elif name == "cpp":
            kernel = import_module(f"{base}._attitude_estimator").batched_ukf_step
        else:
            kernel = module.batched_ukf_step

        def batched(q: Any, w: Any, p: Any, dt: float, reading: Any) -> Any:
            return kernel(q, w, p, PSD, dt, reading, sensors, **kwargs)

        return batched

    kind = "ukf" if filter_name == "sequential_ukf" else "srukf"
    if name == "python":
        kernel = import_module(f"{base}.attitude_sequential_{kind}").step
    elif name == "cpp":
        kernel = getattr(import_module(f"{base}._attitude_estimator"), f"{kind}_step")
    else:
        kernel = getattr(module, f"{kind}_step")

    def sequential(q: Any, w: Any, p: Any, dt: float, reading: Any) -> Any:
        if name == "rust":
            return kernel(q, w, p, PSD, dt, reading, sensors, kwargs["references"], **options)
        return kernel(q, w, p, PSD, dt, reading, sensors, **kwargs, **options)

    return sequential


def _rotation_angle(q: np.ndarray) -> float:
    """Angle of the rotation a quaternion represents, in radians."""
    q = np.asarray(q, float)
    return float(2.0 * np.arctan2(np.linalg.norm(q[1:]), abs(q[0])))


def _quaternion_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a * conj(b)`` for scalar-first quaternions."""
    w1, v1 = a[0], a[1:]
    w2, v2 = b[0], -b[1:]
    return np.concatenate(([w1 * w2 - v1 @ v2], w1 * v2 + w2 * v1 + np.cross(v1, v2)))


def _unit(x: float, y: float) -> np.ndarray:
    v = np.array([x, y, 1.0])
    return v / np.linalg.norm(v)


def _reading(direction: np.ndarray, bias: Any = (0.0, 0.0)) -> np.ndarray:
    """What the sensor reports for a unit direction in its frame: the two ``atan2`` angles."""
    return np.array([np.arctan2(direction[0], direction[2]), np.arctan2(direction[1], direction[2])]) + np.asarray(bias)


@pytest.mark.parametrize("filter_name", FILTERS)
@pytest.mark.parametrize("variance", (1.0, 0.16))
def test_target_on_the_boresight_leaves_a_correct_attitude_alone(
    adcs_api: Any, filter_name: str, variance: float
) -> None:
    """The estimate is exactly right and the target sits on the boresight.

    The prior is symmetric about the boresight, so the correction is zero by
    symmetry. Closed form: the sigma points about each axis come in pairs
    ``+-c e`` whose mean direction is parallel to the boresight.
    """
    step = _step(adcs_api, filter_name, np.array([0.0, 0.0, 1.0]), NOISE_VARIANCE, (0.0, 0.0))
    p = np.diag([variance] * 3 + [1e-4] * 3)
    q, w, p1 = step(IDENTITY.copy(), np.zeros(3), p, 0.0, np.zeros(2))
    assert _rotation_angle(np.asarray(q)) < 1e-12
    np.testing.assert_allclose(w, 0.0, atol=1e-12)
    assert np.all(np.isfinite(p1))


@pytest.mark.parametrize("filter_name", FILTERS)
@pytest.mark.parametrize("variance", (1.0, 0.16))
@pytest.mark.parametrize("offset", (1e-12, -1e-12, 1e-9, -1e-9))
@pytest.mark.parametrize("axes", ((1.0, 1.0), (1.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)))
def test_matched_reference_and_reading_do_not_jump_with_the_sign_of_the_offset(
    adcs_api: Any, filter_name: str, variance: float, offset: float, axes: tuple[float, float]
) -> None:
    """The target is a hair off the boresight and the reading says so exactly.

    The attitude is right, so the correction must go to zero with the offset
    (bound in the module docstring). The angle comparison it replaces gave
    15 degrees for +1e-12 and 0 for -1e-12 at a prior variance of 1.
    """
    direction = _unit(axes[0] * offset, axes[1] * offset)
    step = _step(adcs_api, filter_name, direction, NOISE_VARIANCE, (0.0, 0.0))
    p = np.diag([variance] * 3 + [1e-4] * 3)
    q, w, _ = step(IDENTITY.copy(), np.zeros(3), p, 0.0, _reading(direction))
    bound = 300.0 * abs(offset) * np.hypot(*axes)
    assert _rotation_angle(np.asarray(q)) < bound
    np.testing.assert_allclose(w, 0.0, atol=bound)


@pytest.mark.parametrize("filter_name", FILTERS)
@pytest.mark.parametrize("axis", (0, 1))
def test_off_axis_posterior_is_continuous_across_the_rear_cut(
    adcs_api: Any, filter_name: str, axis: int
) -> None:
    """One channel stays at atan(0.45) while the other crosses zero.

    The direction and the two readings vary smoothly. Compare rotations
    directly, because reflected errors can have exactly equal magnitudes.
    The rate correlation also probes the state/measurement cross-covariance.
    """
    prior = np.diag([1.0] * 3 + [1e-4] * 3)
    prior[axis, 3 + axis] = prior[3 + axis, axis] = 0.002

    def posterior(offset: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        direction = _unit(0.45, offset) if axis == 0 else _unit(offset, 0.45)
        step = _step(adcs_api, filter_name, direction, NOISE_VARIANCE, (0.0, 0.0))
        q, w, p = step(IDENTITY.copy(), np.zeros(3), prior.copy(), 0.0, _reading(direction))
        q = np.asarray(q)
        return (q if q[0] >= 0.0 else -q), np.asarray(w), np.asarray(p)

    centre = posterior(0.0)
    for epsilon in (1e-9, 1e-12):
        left, right = posterior(-epsilon), posterior(epsilon)
        for a, b in ((left, right), (left, centre), (centre, right)):
            # At small angles the quaternion chord length is half the rotation.
            assert 2.0 * np.linalg.norm(a[0] - b[0]) < 10 * epsilon
            np.testing.assert_allclose(a[1], b[1], rtol=0, atol=epsilon)
            np.testing.assert_allclose(a[2], b[2], rtol=0, atol=50 * epsilon)


@pytest.mark.parametrize("filter_name", FILTERS)
def test_ambiguous_sigma_angle_keeps_its_variance(adcs_api: Any, filter_name: str) -> None:
    """Closed-form gain for a displaced y reading and a correlated x rate.

    At (0.45, 0, 1), x rotations give y angles -/+a, z rotations give
    +/-atan(0.45 sin a) and each rear-facing y rotation gives +/-pi with
    equal probability. The latter contribute variance but no signed cross
    moment. The two angle channels are uncorrelated by reflection symmetry.
    Each off-centre point has weight 1/(2 a^2). The x rate couples only
    to the x rotation. Its covariance is unaffected by the attitude reset.
    The closed form is that of the plain update, so the sequential and
    augmented filters run with their underweighting (on by default) switched
    off.
    """
    direction = _unit(0.45, 0.0)
    options = {} if filter_name == "batched_ukf" else {"fine_sensor_underweighting": False}
    step = _step(adcs_api, filter_name, direction, NOISE_VARIANCE, (0.0, 0.0), **options)
    prior = np.diag([1.0] * 3 + [1e-4] * 3)
    cross = 0.002
    prior[0, 3] = prior[3, 0] = cross
    angle = np.sqrt(3.0 if filter_name.startswith("augmented") else 6.0)
    rear = sum(np.cos(angle) + sign * 0.45 * np.sin(angle) < 0 for sign in (-1, 1))
    variance = 1.0 + (np.arctan(0.45 * np.sin(angle)) / angle) ** 2
    variance += rear * np.pi**2 / (2.0 * angle**2) + NOISE_VARIANCE
    observed = _reading(direction) + np.array([0.0, 0.01])
    _, w, p = step(IDENTITY.copy(), np.zeros(3), prior.copy(), 0.0, observed)
    np.testing.assert_allclose(w[0], -cross * 0.01 / variance, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(
        np.asarray(p)[3, 3], prior[3, 3] - cross**2 / variance, rtol=1e-9, atol=1e-15
    )
    assert np.linalg.eigvalsh(p).min() > 0.0


@pytest.mark.parametrize("filter_name", FILTERS)
@pytest.mark.parametrize("bias", ((0.0, 0.0), (0.002, -0.001)))
def test_matched_reading_with_a_fixed_bias_is_still_a_zero_correction(
    adcs_api: Any, filter_name: str, bias: tuple[float, float]
) -> None:
    """The reading is the angles of the true direction plus the sensor's fixed bias."""
    direction = _unit(1e-10, -1e-10)
    step = _step(adcs_api, filter_name, direction, NOISE_VARIANCE, bias)
    p = np.diag([1.0] * 3 + [1e-4] * 3)
    q, _, _ = step(IDENTITY.copy(), np.zeros(3), p, 0.0, _reading(direction, bias))
    assert _rotation_angle(np.asarray(q)) < 300.0 * 1.5e-10


@pytest.mark.parametrize("filter_name", FILTERS)
@pytest.mark.parametrize("offset", (0.0, 1e-9, -1e-9, 1e-3))
def test_fine_sensor_at_a_pole_or_cancellation(
    adcs_api: Any, filter_name: str, offset: float
) -> None:
    """Approach both sides of a singular projection and of a signed mean.

    For a diagonal prior the rotation is gamma * sigma. At pi/2 the
    projection of the target onto one of the angle planes vanishes.
    Past pi/2 the on-axis cosine sum is 1 - (3 - cos(c)) / gamma**2.
    For the plain filters the chart cap fixes c and gamma = c / sigma.
    For the augmented default gamma**2 = 3 and the sum changes sign at
    the pole. Test both filters with their own defaults.
    """
    direction = _unit(offset, -offset)
    step = _step(adcs_api, filter_name, direction, NOISE_VARIANCE, (0.0, 0.0))
    if filter_name.startswith("augmented"):
        widths = (np.pi / (2.0 * np.sqrt(3.0)),)
    else:
        cap = 2.0 * np.arcsin(0.95)
        widths = (np.pi / (2.0 * np.sqrt(6.0)), cap / np.sqrt(3.0 - np.cos(cap)))
    for width in widths:
        for side in (-1e-9, 0.0, 1e-9):
            p = np.diag([(width + side) ** 2] * 3 + [1e-4] * 3)
            z = _reading(direction)
            q, _, p1 = step(IDENTITY.copy(), np.zeros(3), p.copy(), 0.0, z)
            assert _rotation_angle(np.asarray(q)) < 1e-7 + 1e-3 * abs(offset)
            assert np.all(np.isfinite(p1))
            # A real offset must still drive a correction on the observed
            # axis. Returning the prior for every wide reading would fail.
            q2, _, _ = step(
                IDENTITY.copy(), np.zeros(3), p.copy(), 0.0, z + np.array([1e-5, 0.0])
            )
            assert 1e-8 < _rotation_angle(np.asarray(q2)) < 3e-5


@pytest.mark.parametrize("filter_name", FILTERS)
@pytest.mark.parametrize("axis", (0, 1))
def test_sigma_point_on_a_projection_pole_does_not_jump(
    adcs_api: Any, filter_name: str, axis: int
) -> None:
    """One sigma point turns the target onto a pole of the other angle (issue #1037).

    The target is along ``(0.45, e, 1)`` (or ``(e, 0.45, 1)``), the attitude is
    right and the reading matches. Each filter uses its default sigma spread
    ``gamma`` (sqrt(3) for the augmented filters, sqrt(6) for the others) and a
    per-axis attitude standard deviation ``(pi/2 - atan(0.45)) / gamma``. The
    sigma point rotated by ``pi/2 - atan(0.45)`` turns the target onto the
    sensor's x (or y) axis, where both arguments of the other angle's
    ``atan2`` are about ``e``. That angle then followed the sign of ``e``: the
    augmented estimates for ``e = +-1e-9`` were 15.3 degrees apart, the
    sequential 5.7 and the batched 6.2.

    The posterior must not depend on the sign of ``e`` beyond the size of
    ``e``, and must vary continuously as the sigma point crosses the pole. A
    step of 0.004 rad in ``e`` may move the estimate by at most 1 degree.
    """
    gamma = np.sqrt(3.0 if filter_name.startswith("augmented") else 6.0)
    sigma = (0.5 * np.pi - np.arctan(0.45)) / gamma
    prior = np.diag([sigma**2] * 3 + [1e-4] * 3)

    def posterior(offset: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        direction = _unit(0.45, offset) if axis == 0 else _unit(offset, 0.45)
        step = _step(adcs_api, filter_name, direction, NOISE_VARIANCE, (0.0, 0.0))
        q, w, p = step(IDENTITY.copy(), np.zeros(3), prior.copy(), 0.0, _reading(direction))
        q = np.asarray(q)
        return (q if q[0] >= 0.0 else -q), np.asarray(w), np.asarray(p)

    epsilon = 1e-9
    left, centre, right = posterior(-epsilon), posterior(0.0), posterior(epsilon)
    for a, b in ((left, right), (left, centre), (centre, right)):
        assert 2.0 * np.linalg.norm(a[0] - b[0]) < 10 * epsilon
        np.testing.assert_allclose(a[1], b[1], rtol=0, atol=10 * epsilon)
        np.testing.assert_allclose(a[2], b[2], rtol=0, atol=50 * epsilon)
        assert np.linalg.eigvalsh(a[2]).min() > 0.0

    estimates = [posterior(offset)[0] for offset in np.linspace(-0.2, 0.2, 101)]
    steps = [_rotation_angle(_quaternion_difference(a, b)) for a, b in pairwise(estimates)]
    assert np.degrees(max(steps)) < 1.0


@pytest.mark.parametrize("filter_name", FILTERS)
@pytest.mark.parametrize("axis", (0, 1))
def test_small_prior_follows_the_linear_kalman_update(
    adcs_api: Any, filter_name: str, axis: int
) -> None:
    """Prior std 1e-3 rad, reading 1e-3 rad away from the prediction, R = 1e-6 rad^2.

    The linear update is ``d = delta * P / (P + R)`` = ``delta / 2``. A rotation
    ``d`` about the body y axis moves the boresight target towards +x by ``d``;
    about the body x axis, towards -y. Second-order terms are of the order of
    the prior variance, 1e-6.
    """
    sigma, delta, noise = 1e-3, 1e-3, 1e-6
    step = _step(adcs_api, filter_name, np.array([0.0, 0.0, 1.0]), noise, (0.0, 0.0))
    reading = np.zeros(2)
    reading[axis] = delta
    p = np.diag([sigma**2] * 3 + [1e-8] * 3)
    q, _, _ = step(IDENTITY.copy(), np.zeros(3), p, 0.0, reading)
    q = np.asarray(q)
    q = q if q[0] >= 0 else -q
    rotation_vector = 2.0 * q[1:]
    expected = np.zeros(3)
    expected[1 - axis] = (1.0 if axis == 0 else -1.0) * delta * sigma**2 / (sigma**2 + noise)
    np.testing.assert_allclose(rotation_vector, expected, atol=2e-6 * delta * 1e3, rtol=2e-3)


@pytest.mark.parametrize(
    "estimator_name",
    ("batched", "augmented_ukf", "augmented_srukf", "sequential_ukf", "sequential_srukf"),
)
@pytest.mark.parametrize("backend", sorted(SIMULATE_BACKENDS))
def test_correct_attitude_stays_correct_through_simulate(backend: str, estimator_name: str) -> None:
    """A fine Earth sensor on the boresight with a correct, wide prior (variance 1).

    The truth is held at [1, 0, 0, 0] with zero rates; the Earth is on the
    boresight at t = 0 and drifts away at the orbit rate (about 0.03 degree
    per 0.5 s step), and the first reading is within 3e-7 rad of the
    boresight. The attitude error at t = 0 may be the size of the reading
    noise (1e-6 rad = 6e-5 degree), not 13 degrees.
    """
    cls = {
        "batched": AttitudeBatchedUKF,
        "augmented_ukf": AugmentedAttitudeUKF,
        "augmented_srukf": AugmentedAttitudeSRUKF,
        "sequential_ukf": AttitudeSequentialUKF,
        "sequential_srukf": AttitudeSequentialSRUKF,
    }[estimator_name]
    estimator = cls(IDENTITY, np.zeros(3), np.diag([1, 1, 1, 1e-4, 1e-4, 1e-4]), 1e-12)
    sensors = [
        FineEarthSensor(np.zeros(3), IDENTITY, IDENTITY, np.eye(2) * 1e-12, np.zeros(2), np.deg2rad([60.0, 60.0]))
    ]
    satellite = Satellite(
        SatelliteGeometry(10.0, np.diag([0.1, 0.1, 0.1]), []),
        ADCSSubsystem(sensors=sensors, estimator=estimator),
    )
    state = State(
        AttitudeState(IDENTITY, np.zeros(3)),
        OrbitalState.from_cartesian((0, 0, -6878137.0), (0, 7612.6, 0), 2461000.5),
    )
    result = simulate(
        satellite,
        Environment(planetary_body=Earth(), ephemeris=DE421()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=0.5, progress=False),
        onboard_inputs=OnboardInputs(orbit="ideal"),
        backend=SIMULATE_BACKENDS[backend],
        resultsformat=ResultsFormat(estimated_attitude=True, fine_earth_sensor_reading=True),
        seed=7,
    )
    fields = next(iter(result.satellites.values())).fields
    first_reading = np.asarray(fields["fine_earth_sensor_reading"][0])
    assert np.all(np.abs(first_reading) < 1e-6)
    error = np.degrees(_rotation_angle(np.asarray(fields["estimated_attitude"][0])))
    assert error < 1e-3
