"""Plotted line data of the shared plots against hand-computed values."""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from GenADCS.backends.shared.plotting import close_all as close_all_module
from GenADCS.backends.shared.plotting.plot import (
    AbsoluteKnowledgeErrorQuaternionPlot,
    AbsolutePointingErrorPlot,
    AccelerometerPlot,
    AttitudeControlErrorPlot,
    AttitudePlot,
    CoarseSunSensorPlot,
    EstimatedAttitudeCovariancePlot,
    EstimatedRateCovariancePlot,
    FineEarthSensorPlot,
    FineSunSensorPlot,
    GNSSPositionPlot,
    GNSSVelocityPlot,
    GyroscopePlot,
    KalmanGainPlot,
    MagnetometerPlot,
    MeasurementInnovationCovariancePlot,
    MeasurementInnovationPlot,
    MeasurementResidualPlot,
    StarTrackerPlot,
    plot,
)
from GenADCS.backends.shared.simulationresult.simulationresult import (
    SatelliteResult,
    SimulationResult,
)

TIMES = np.array([0.0, 1.0, 2.0, 3.0])


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")
    close_all_module._control_figure = None


def _result(**fields):
    rows = {name: np.asarray(value, dtype=float) for name, value in fields.items()}
    satellite = SatelliteResult(TIMES, rows, {})
    return SimulationResult(2461000.5, 1, "Python", {"sat_000": satellite})


def _lines(panel, **fields):
    """Draw one panel and return its lines' y data, in drawing order."""
    fig, ax = plot(_result(**fields), panel)
    assert not ax.texts, [text.get_text() for text in ax.texts]
    return [np.asarray(line.get_ydata(), dtype=float) for line in ax.lines], ax


def _multiply(a, b):
    """Hamilton product of scalar-first quaternions."""
    return np.array([
        a[0] * b[0] - a[1:] @ b[1:],
        *(a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])),
    ])


def _about(axis, angle_deg):
    half = np.deg2rad(angle_deg) / 2.0
    return np.array([np.cos(half), *(np.sin(half) * np.asarray(axis, dtype=float))])


def _spinning_attitudes():
    """Body-from-GCRF attitudes that turn about a tilted inertial axis."""
    tilt = np.array([1.0, 2.0, 2.0]) / 3.0
    return np.array([_about(tilt, 40.0 + 25.0 * k) for k in range(len(TIMES))])


# ---- attitude error components are along the body axes -----------------------------------------

@pytest.mark.parametrize("axis", [0, 1, 2])
def test_knowledge_error_components_are_body_frame(axis):
    # The estimated body frame is the true body frame turned 1 deg about one
    # body axis: q_est = dq * q_true, so q_true * conj(q_est) = conj(dq).
    unit = np.eye(3)[axis]
    truth = _spinning_attitudes()
    estimate = np.array([_multiply(_about(unit, 1.0), q) for q in truth])
    lines, _ = _lines(AbsoluteKnowledgeErrorQuaternionPlot(),
                      satellite_attitude=truth, estimated_attitude=estimate)
    assert len(lines) == 3
    for component, line in enumerate(lines):
        np.testing.assert_allclose(line, -unit[component], atol=1e-9)


@pytest.mark.parametrize("panel_type, first", [
    (AbsolutePointingErrorPlot, "satellite_attitude"),
    (AttitudeControlErrorPlot, "estimated_attitude"),
])
def test_pointing_error_components_are_body_frame(panel_type, first):
    # The body is 2 deg about body y away from the goal at every sample.
    goal = _spinning_attitudes()
    body = np.array([_multiply(_about((0.0, 1.0, 0.0), 2.0), q) for q in goal])
    lines, _ = _lines(panel_type(), **{first: body, "goal_attitude": goal})
    np.testing.assert_allclose(lines[0], 0.0, atol=1e-9)
    np.testing.assert_allclose(lines[1], 2.0, atol=1e-9)
    np.testing.assert_allclose(lines[2], 0.0, atol=1e-9)
    magnitude, _ = _lines(panel_type(option="magnitude"), **{first: body, "goal_attitude": goal})
    np.testing.assert_allclose(magnitude[0], 2.0, atol=1e-9)


# ---- option="vector" compares the same body axis on both attitudes ------------------------------

@pytest.mark.parametrize("axis", [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, -2.0, 0.5)])
@pytest.mark.parametrize("panel_type, first", [
    (AbsolutePointingErrorPlot, "satellite_attitude"),
    (AttitudeControlErrorPlot, "estimated_attitude"),
])
def test_vector_error_is_zero_under_perfect_tracking(panel_type, first, axis):
    attitudes = _spinning_attitudes()
    lines, _ = _lines(panel_type(option="vector", axis=axis),
                      **{first: attitudes, "goal_attitude": attitudes})
    assert len(lines) == 1
    # arccos near 1 loses half the digits, so 1e-6 deg is the floor here.
    np.testing.assert_allclose(lines[0], 0.0, atol=1e-5)


@pytest.mark.parametrize("axis, expected", [
    ((1.0, 0.0, 0.0), 30.0),   # x swings by the full 30 deg
    ((0.0, 1.0, 0.0), 30.0),
    ((0.0, 0.0, 1.0), 0.0),    # the rotation axis itself does not move
    ((1.0, 0.0, 1.0), np.rad2deg(np.arccos(0.5 + 0.5 * np.cos(np.deg2rad(30.0))))),
])
def test_vector_error_for_a_30_deg_turn_about_body_z(axis, expected):
    goal = _spinning_attitudes()
    truth = np.array([_multiply(_about((0.0, 0.0, 1.0), 30.0), q) for q in goal])
    lines, _ = _lines(AbsolutePointingErrorPlot(option="vector", axis=axis),
                      satellite_attitude=truth, goal_attitude=goal)
    np.testing.assert_allclose(lines[0], expected, atol=1e-5)


# ---- option="eigenvalues" ----------------------------------------------------------------------

@pytest.mark.parametrize("panel_type, field", [
    (EstimatedAttitudeCovariancePlot, "estimated_attitude_covariance"),
    (EstimatedRateCovariancePlot, "estimated_rate_covariance"),
    (MeasurementInnovationCovariancePlot, "measurement_innovation_covariance"),
])
def test_covariance_eigenvalues_option_draws_principal_standard_deviations(panel_type, field):
    # Eigenvalues of [[2, 1, 0], [1, 2, 0], [0, 0, 0.25]] are 3, 1 and 0.25.
    correlated = np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 0.25]]).ravel()
    rows = np.tile(correlated, (len(TIMES), 1))
    rows[2] = np.nan  # a sample with no estimate
    lines, ax = _lines(panel_type(option="eigenvalues"), **{field: rows})
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["largest", "middle", "smallest"]
    for line, expected in zip(lines, (np.sqrt(3.0), 1.0, 0.5)):
        np.testing.assert_allclose(line[[0, 1, 3]], expected, rtol=1e-12)
        assert np.isnan(line[2])
    # The other two options are unchanged.
    diagonal, _ = _lines(panel_type(option="individual"), **{field: rows})
    for line, expected in zip(diagonal, (np.sqrt(2.0), np.sqrt(2.0), 0.5)):
        np.testing.assert_allclose(line[[0, 1, 3]], expected, rtol=1e-12)
    trace, _ = _lines(panel_type(option="trace"), **{field: rows})
    np.testing.assert_allclose(trace[0][[0, 1, 3]], np.sqrt(4.25), rtol=1e-12)


@pytest.mark.parametrize("panel_type, field", [
    (MeasurementInnovationPlot, "measurement_innovation"),
    (MeasurementResidualPlot, "measurement_residual"),
])
def test_measurement_norm_keeps_one_and_two_coordinate_updates(panel_type, field):
    rows = [[-2, np.nan, np.nan], [3, 4, np.nan], [np.nan] * 3, [3, np.nan, 4]]
    lines, ax = _lines(panel_type(option="trace"), **{field: rows})
    np.testing.assert_allclose(lines[0], [2, 5, np.nan, np.nan])
    assert "[rad]" not in ax.get_ylabel()  # Gyro updates use rad/s, for example.


@pytest.mark.parametrize("mode", ["single", "spaghetti", "1sigma", "10-90"])
def test_isolated_measurements_are_visible_without_bridging_missing_ticks(mode):
    rows = [[3, 4, np.nan], [np.nan] * 3, [5, 12, np.nan], [np.nan] * 3]
    run = _result(measurement_innovation=rows)
    fig, ax = plot(run, MeasurementInnovationPlot(option="trace"), mode=mode)
    line, = ax.lines
    np.testing.assert_allclose(line.get_ydata(), [5, np.nan, 13, np.nan])
    fig.canvas.draw()
    visible = np.asarray(fig.canvas.buffer_rgba()).copy()
    line.set_visible(False)
    fig.canvas.draw()
    assert np.any(visible != np.asarray(fig.canvas.buffer_rgba()))


def test_only_isolated_measurements_get_default_markers():
    rows = [[3, 4, np.nan], [0, 1, np.nan], [np.nan] * 3, [5, 12, np.nan]]
    panel = MeasurementResidualPlot(option="trace")
    _, ax = _lines(panel, measurement_residual=rows)
    np.testing.assert_array_equal(ax.lines[0].get_markevery(), [3])
    assert panel.plot_kwargs == {}
    for override in ({"marker": "None"}, {"marker": "x", "markevery": 2}):
        custom = MeasurementResidualPlot(option="trace", plot_kwargs=override)
        _, ax = _lines(custom, measurement_residual=rows)
        assert ax.lines[0].get_marker() == override["marker"]
        assert ax.lines[0].get_markevery() == override.get("markevery")


def test_padded_innovation_covariance_keeps_active_standard_deviations():
    rows = np.full((len(TIMES), 3, 3), np.nan)
    rows[0, 0, 0] = 4
    rows[1, :2, :2] = [[5, 4], [4, 5]]  # Eigenvalues 9 and 1.
    rows[3, 0, :2] = [4, 1]  # Broken two-coordinate block, not scalar padding.
    fields = {"measurement_innovation_covariance": rows.reshape(len(TIMES), -1)}
    trace, ax = _lines(MeasurementInnovationCovariancePlot(option="trace"), **fields)
    np.testing.assert_allclose(trace[0], [2, np.sqrt(10), np.nan, np.nan])
    assert "[rad]" not in ax.get_ylabel()
    lines, ax = _lines(MeasurementInnovationCovariancePlot(option="eigenvalues"), **fields)
    assert _labels(ax) == ["largest", "smallest"]
    np.testing.assert_allclose(lines[0], [2, 3, np.nan, np.nan])
    np.testing.assert_allclose(lines[1], [np.nan, 1, np.nan, np.nan])
    assert np.isnan(lines[2]).all()


def test_padded_gain_keeps_active_singular_values():
    rows = np.full((len(TIMES), 6, 3), np.nan)
    rows[0, :, 0] = [0, 0, 0, 0, -2, 0]
    rows[1, :, :2] = 0
    rows[1, 0, 0], rows[1, 5, 1] = 3, -4  # Orthogonal columns.
    rows[3, 0, 0] = 7  # Incomplete column.
    fields = {"kalman_gain": rows.reshape(len(TIMES), -1)}
    trace, _ = _lines(KalmanGainPlot(option="trace"), **fields)
    np.testing.assert_allclose(trace[0], [2, 5, np.nan, np.nan])
    lines, ax = _lines(KalmanGainPlot(option="eigenvalues"), **fields)
    assert _labels(ax) == ["largest singular value", "smallest singular value"]
    np.testing.assert_allclose(lines[0], [2, 4, np.nan, np.nan])
    np.testing.assert_allclose(lines[1], [np.nan, 3, np.nan, np.nan])
    assert np.isnan(lines[2]).all()


def test_mixed_measurement_widths_use_rank_labels_unless_overridden():
    rows = np.full((len(TIMES), 3, 3), np.nan)
    rows[0, :2, :2] = np.eye(2)
    rows[1] = np.eye(3)
    fields = {"measurement_innovation_covariance": rows.reshape(len(TIMES), -1)}
    panel = MeasurementInnovationCovariancePlot(option="eigenvalues")
    _, ax = _lines(panel, **fields)
    assert _labels(ax) == ["largest", "second largest", "third largest"]
    labels = ["first", "second", "third"]
    custom = MeasurementInnovationCovariancePlot(option="eigenvalues", labels=labels)
    _, ax = _lines(custom, **fields)
    assert _labels(ax) == labels


def test_kalman_gain_eigenvalues_option_draws_singular_values():
    # Columns are orthogonal with norms 3, 2 and 1, so those are the singular values.
    gain = np.zeros((6, 3))
    gain[1, 0], gain[4, 1], gain[0, 2] = 3.0, -2.0, 1.0
    rows = np.tile(gain.ravel(), (len(TIMES), 1))
    rows[0] = np.nan
    lines, _ = _lines(KalmanGainPlot(option="eigenvalues"), kalman_gain=rows)
    assert len(lines) == 3
    for line, expected in zip(lines, (3.0, 2.0, 1.0)):
        np.testing.assert_allclose(line[1:], expected, rtol=1e-12)
        assert np.isnan(line[0])
    norm, _ = _lines(KalmanGainPlot(option="trace"), kalman_gain=rows)
    np.testing.assert_allclose(norm[0][1:], np.sqrt(14.0), rtol=1e-12)


# ---- every sensor of a kind is drawn -----------------------------------------------------------

def _columns(width, offset=0.0):
    """One distinct, time-varying column per index: value = offset + 10 * column + time."""
    return offset + 10.0 * np.arange(width)[None, :] + TIMES[:, None]


def _labels(ax):
    return [text.get_text() for text in ax.get_legend().get_texts()]


def test_coarse_sun_sensor_plot_draws_all_six_sensors():
    clean, reading = _columns(6), _columns(6, 0.5)
    lines, ax = _lines(CoarseSunSensorPlot(),
                       coarse_sun_sensor_clean=clean, coarse_sun_sensor_reading=reading)
    assert len(lines) == 12
    for index in range(6):
        np.testing.assert_array_equal(lines[index], clean[:, index])
        np.testing.assert_array_equal(lines[6 + index], reading[:, index])
    assert _labels(ax) == ([f"clean [{i}]" for i in range(6)]
                           + [f"noisy + bias [{i}]" for i in range(6)])
    # One colour per sensor, shared by its clean and noisy lines.
    colors = [line.get_color() for line in ax.lines]
    assert colors[:6] == colors[6:] and len(set(colors[:6])) == 6


def test_single_coarse_sun_sensor_plot_is_unchanged():
    clean, reading = _columns(1), _columns(1, 0.5)
    lines, ax = _lines(CoarseSunSensorPlot(),
                       coarse_sun_sensor_clean=clean, coarse_sun_sensor_reading=reading)
    assert len(lines) == 2
    assert _labels(ax) == ["clean", "noisy + bias"]
    assert [line.get_color() for line in ax.lines] == ["C0", "C1"]


@pytest.mark.parametrize("panel_type, name, width, components, scale", [
    (GyroscopePlot, "gyroscope", 3, ("x", "y", "z"), 1.0),
    (MagnetometerPlot, "magnetometer", 3, ("x", "y", "z"), 1.0),
    (AccelerometerPlot, "accelerometer", 3, ("x", "y", "z"), 1.0),
    (StarTrackerPlot, "autonomous_star_tracker", 4, ("q0", "q1", "q2", "q3"), 1.0),
    (FineSunSensorPlot, "fine_sun_sensor", 2, ("alpha", "beta"), 180.0 / np.pi),
    (FineEarthSensorPlot, "fine_earth_sensor", 2, ("alpha", "beta"), 180.0 / np.pi),
])
@pytest.mark.parametrize("count", [1, 3])
def test_vector_sensor_plots_draw_every_sensor(panel_type, name, width, components, scale, count):
    clean, reading = _columns(count * width), _columns(count * width, 0.5)
    lines, ax = _lines(panel_type(), **{name + "_clean": clean, name + "_reading": reading})
    assert len(lines) == 2 * count * width
    for column in range(count * width):
        np.testing.assert_allclose(lines[column], scale * clean[:, column], rtol=1e-13)
        np.testing.assert_allclose(lines[count * width + column], scale * reading[:, column], rtol=1e-13)
    suffixes = [""] if count == 1 else [f" [{i}]" for i in range(count)]
    assert _labels(ax) == [f"{kind} {component}{suffix}" for kind in ("clean", "noisy + bias")
                           for suffix in suffixes for component in components]


@pytest.mark.parametrize("count", [1, 2])
def test_gnss_plots_draw_every_receiver(count):
    clean, reading = 1000.0 * _columns(6 * count), 1000.0 * _columns(6 * count, 0.5)
    for panel_type, first in ((GNSSPositionPlot, 0), (GNSSVelocityPlot, 3)):
        lines, ax = _lines(panel_type(), gnss_clean=clean, gnss_reading=reading)
        assert len(lines) == 6 * count
        expected = [source[:, 6 * receiver + first + axis] / 1000.0
                    for source in (clean, reading) for receiver in range(count) for axis in range(3)]
        for line, values in zip(lines, expected):
            np.testing.assert_allclose(line, values, rtol=1e-13)
        suffixes = [""] if count == 1 else [" [0]", " [1]"]
        assert _labels(ax) == [f"{kind} {axis}{suffix}" for kind in ("clean", "noisy + bias")
                               for suffix in suffixes for axis in "xyz"]


def test_sensor_plot_reports_a_width_that_is_not_a_whole_number_of_sensors():
    fig, ax = plot(_result(gyroscope_clean=_columns(4)), GyroscopePlot(reading=False))
    assert "multiple of 3 columns" in ax.texts[0].get_text()


# ---- plot() creates nothing but the returned figure unless it is shown in a GUI -----------------

def _attitude_result():
    return _result(satellite_attitude=_spinning_attitudes())


def test_plot_without_show_creates_only_the_returned_figure():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig, _ = plot(_attitude_result(), AttitudePlot())
    assert plt.get_fignums() == [fig.number]
    assert plt.gcf() is fig
    assert close_all_module._control_figure is None


def test_plot_with_show_on_a_backend_without_windows_adds_no_control_figure(monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: shown.append(kwargs))
    fig, _ = plot(_attitude_result(), AttitudePlot(), show=True)
    assert plt.get_fignums() == [fig.number]
    assert shown == [{"block": False}]


def test_plot_with_show_on_a_gui_backend_adds_the_control_figure_once(monkeypatch):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    shown = []
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: shown.append(kwargs))
    # Stand in for a GUI canvas: this attribute is what tells them apart from Agg.
    monkeypatch.setattr(FigureCanvasAgg, "required_interactive_framework", "headless", raising=False)

    hidden, _ = plot(_attitude_result(), AttitudePlot())
    assert plt.get_fignums() == [hidden.number] and shown == []

    first, _ = plot(_attitude_result(), AttitudePlot(), show=True)
    control = close_all_module._control_figure
    assert control is not None and control is not first
    assert plt.get_fignums() == [hidden.number, first.number, control.number]
    assert plt.gcf() is first  # plt.savefig() after plot() saves the plot, not the button
    assert shown == [{"block": False}]  # shown once, by plot() itself

    second, _ = plot(_attitude_result(), AttitudePlot(), show=True)
    assert close_all_module._control_figure is control
    assert len(plt.get_fignums()) == 4 and plt.gcf() is second


def test_subplot_options_are_separate_from_the_figure():
    settings = {"facecolor": "red", "sharey": True, "squeeze": False,
                "subplot_kw": {"frameon": True}, "gridspec_kw": {"height_ratios": [1, 2]}}
    fig, axes = plot(_attitude_result(), AttitudePlot(), AttitudePlot(),
                     figure_kwargs={"facecolor": "blue"}, subplot_kwargs=settings)
    assert axes.shape == (2, 1)
    first, second = axes[:, 0]
    assert first.get_shared_y_axes().joined(first, second)
    assert first.get_gridspec().get_height_ratios() == [1, 2]
    assert first.get_facecolor() == second.get_facecolor() == (1.0, 0.0, 0.0, 1.0)
    assert fig.get_facecolor() == (0.0, 0.0, 1.0, 1.0)
    assert settings["sharey"] and settings["subplot_kw"] == {"frameon": True}


@pytest.mark.parametrize("sharey", [False, True])
def test_unrecognized_field_does_not_hide_other_panels(sharey):
    from GenADCS.backends.shared.plotting.plot import Subplot

    _, axes = plot(_attitude_result(), Subplot("satellite_attitdue"), AttitudePlot(),
                   subplot_kwargs={"sharey": sharey})
    assert "satellite_attitdue" in axes[0].texts[0].get_text()
    assert not axes[0].lines
    assert axes[1].lines and not axes[1].texts
    assert len(axes[1].get_xticks()) and len(axes[1].get_yticks())


def test_failed_panel_leaves_shared_tick_positions_intact():
    from GenADCS.backends.shared.plotting.plot import Subplot

    ticks = {"xticks": [0.5, 2.5], "yticks": [0.25, 0.75]}
    panel = AttitudePlot(axes_kwargs=ticks)
    _, axes = plot(_attitude_result(), panel, Subplot("missing"), subplot_kwargs={"sharey": True})
    np.testing.assert_array_equal(axes[0].get_xticks(), ticks["xticks"])
    np.testing.assert_array_equal(axes[0].get_yticks(), ticks["yticks"])
    assert len(axes[0].get_xticklabels()) == len(ticks["xticks"])


def test_failed_left_panel_leaves_shared_y_labels_visible():
    from GenADCS.backends.shared.plotting.plot import Subplot

    _, axes = plot(_attitude_result(), Subplot("missing"), AttitudePlot(),
                   layout=(1, 2), subplot_kwargs={"sharey": True})
    assert len(axes[1].get_yticklabels()) > 0


def test_unused_bottom_panel_keeps_labels_on_last_visible_panel():
    from GenADCS.backends.shared.plotting.plot import Subplot

    _, axes = plot(_attitude_result(), AttitudePlot(), Subplot("missing"), layout=(3, 1))
    assert len(axes[0].get_xticklabels()) > 0
