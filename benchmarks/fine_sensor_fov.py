"""Compare prediction gates on a local two-angle fine sensor model.

Run from the checkout root with python -m benchmarks.fine_sensor_fov.
The experiment changes neither the hardware nor the flight filters.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr
from scipy.stats import truncnorm

from GenADCS import FineEarthSensor, FineSunSensor

HALF = 0.1
NOISE_SD = 0.001
ANGLE_SD = 0.01


def check_geometry():
    """Check the shared front-facing angular observation against real devices."""
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    for sensor_type in (FineEarthSensor, FineSunSensor):
        device = sensor_type(
            np.zeros(3), identity, identity, np.eye(2) * NOISE_SD**2, np.zeros(2), np.full(2, HALF)
        )
        for angles, visible in [
            ([0.0, 0.0], True),
            ([0.09, -0.09], True),
            ([0.11, 0.0], False),
            ([0.11, 0.11], False),
        ]:
            ray = np.r_[np.tan(angles), 1.0]
            ray /= np.linalg.norm(ray)
            assert bool(device.availability(ray, identity)) == visible
            np.testing.assert_allclose(
                device.noiseless_biasfree_measurement(ray, identity), angles, atol=1e-14
            )
        assert not device.availability(np.array([0.0, 0.0, -1.0]), identity)


def detected_moments(mean, cov, order):
    """Integrate a correlated Gaussian in a box. Integrate y analytically given x."""
    nodes, weights = leggauss(order)
    x = nodes * HALF
    delta = x[None, :] - mean[:, :1]
    # Common density and interval factors cancel in the normalized moments.
    density = weights * np.exp(-0.5 * delta**2 / cov[0, 0])
    center = mean[:, 1, None] + cov[0, 1] * delta / cov[0, 0]
    sd = np.sqrt(cov[1, 1] - cov[0, 1] ** 2 / cov[0, 0])
    lo = (-HALF - center) / sd
    hi = (HALF - center) / sd
    left = np.exp(-0.5 * lo**2) / np.sqrt(2 * np.pi)
    right = np.exp(-0.5 * hi**2) / np.sqrt(2 * np.pi)
    mass = np.where(lo > 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))
    total = np.sum(density * mass, axis=1)
    assert np.all(total > 0)
    first = center * mass + sd * (left - right)
    second = (
        (center**2 + sd**2) * mass
        + 2 * center * sd * (left - right)
        + sd**2 * (lo * left - hi * right)
    )
    mx = (density * mass) @ x / total
    my = (density * first).sum(1) / total
    xx = (density * mass) @ (x**2) / total - mx**2
    yy = (density * second).sum(1) / total - my**2
    xy = (density * first) @ x / total - mx * my
    return np.stack([mx, my], axis=1), np.array([[xx, xy], [xy, yy]]).transpose(2, 0, 1)


def compare(rng, prior, bias_sd):
    """Score only physical detections. The three policies see identical samples."""
    cov = ANGLE_SD**2 * np.array([[1.0, 0.65], [0.65, 1.0]])
    truth = rng.multivariate_normal(prior, cov, 150000)
    truth = truth[(np.abs(truth) <= HALF).all(axis=1)][:4000]
    assert len(truth) == 4000
    bias = rng.normal(scale=bias_sd, size=truth.shape)
    observation = truth + bias + rng.normal(scale=NOISE_SD, size=truth.shape)
    # Integrating out the independent bias is exact for this single observation.
    gain = np.linalg.solve(cov + (bias_sd**2 + NOISE_SD**2) * np.eye(2), cov).T
    posterior = prior + (observation - prior) @ gain.T
    variance = cov - gain @ cov
    selected, constrained = detected_moments(posterior, variance, 512)
    check, check_cov = detected_moments(posterior, variance, 384)
    np.testing.assert_allclose(check, selected, atol=2e-10, rtol=0)
    np.testing.assert_allclose(check_cov, constrained, atol=2e-11, rtol=0)
    visible = np.all(np.abs(prior) <= HALF)
    cases = {
        "gate": (posterior, variance) if visible else (prior, cov),
        "angles": (posterior, variance),
        "both": (selected, constrained),
    }
    for name, (estimate, uncertainty) in cases.items():
        err = truth - estimate
        rmse = np.degrees(np.sqrt(np.mean(err**2)))
        weighted = np.linalg.solve(uncertainty, err[:, :, None])[:, :, 0]
        nees = np.mean(np.sum(err * weighted, axis=1))
        print(f"{prior!s:14} {bias_sd:.3f} {name:7} {rmse:.3f} {nees:.3f}")


def repeat(bias_sd):
    """One static axis. A fixed bias is shared by all repeated observations."""
    noise = np.random.default_rng(7).normal(scale=NOISE_SD, size=(1000, 2))[:, 0]
    prior = 0.2
    for count in (1, 10, 1000):
        obs = np.mean(noise[:count])
        read_var = NOISE_SD**2 / count
        effective = bias_sd**2 + read_var
        gain = ANGLE_SD**2 / (ANGLE_SD**2 + effective)
        mean = prior + gain * (obs - prior)
        sd = np.sqrt(gain * effective)
        # Detection is the same event each time at fixed geometry.
        clipped, var = truncnorm.stats(
            (-HALF - mean) / sd, (HALF - mean) / sd, loc=mean, scale=sd, moments="mv"
        )
        for name, angle, sigma in [("angles", mean, sd), ("both", clipped, np.sqrt(var))]:
            inferred_bias = bias_sd**2 / effective * (obs - angle)
            values = np.degrees([angle, inferred_bias, sigma])
            print(f"{bias_sd:.3f} {count:4} {name:7}", np.round(values, 4))


if __name__ == "__main__":
    check_geometry()
    generator = np.random.default_rng(20261218)
    print("Prior (rad), bias SD (rad), method, per-axis RMSE (deg), two-angle NEES")
    for point in ([0.11, 0.0], [0.11, 0.11], [0.09, 0.09]):
        for uncertainty in (0.0, 0.001, 0.01):
            compare(generator, np.array(point), uncertainty)
    print("Bias SD (rad), samples, method, [angle error, inferred bias, angle SD] (deg)")
    for uncertainty in (0.0, 0.01):
        repeat(uncertainty)
