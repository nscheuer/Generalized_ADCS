"""One process model per estimator-table entry (Python backend).

Each entry of the table carries the model its own estimator asks for. The
expected values are the documented layout of the model tuple (mode and
disturbance bit mask first, inertia second) and the options handed to each
estimator, never the output of the code under test.
"""

import numpy as np

from GenADCS import (
    ADCSSubsystem,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
    Satellite,
    SatelliteGeometry,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    AttitudeEKF,
    AttitudeMEKF,
    AugmentedAttitudeMEKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    build_estimator_table,
    new_estimator_work,
    switch_estimator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSMode,
    ADCSStateMachine,
)
from GenADCS.backends.python.propagation.coupled_propagators._coupled_dynamics import (
    prepare_runtime,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
SATELLITE_INERTIA = np.diag([0.10, 0.12, 0.05])
FILTER_INERTIA = np.diag([0.20, 0.21, 0.04])
GRAVITY_GRADIENT_BIT, DRAG_BIT, SRP_BIT = 1, 4, 8


def _satellite():
    constant = AttitudeMEKF(
        IDENTITY, np.zeros(3), np.eye(6) * 1e-2, 1e-8, propagation="constant_rate"
    )
    own_inertia = AttitudeMEKF(
        IDENTITY, np.zeros(3), np.eye(6) * 1e-2, 1e-8,
        inertia=FILTER_INERTIA, disturbance_torques=["gravity_gradient", "drag"],
    )
    default_model = AttitudeEKF(IDENTITY, np.zeros(3), np.eye(7) * 1e-2, 1e-8)
    augmented = AugmentedAttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-2, 1e-8)
    modes = [
        ADCSMode(name=name, estimator=estimator)
        for name, estimator in (
            ("const", constant),
            ("own", own_inertia),
            ("default", default_model),
            ("aug", augmented),
        )
    ]
    machine = ADCSStateMachine(initial="const", modes=modes, timeline=[])
    satellite = Satellite(
        SatelliteGeometry(4.0, SATELLITE_INERTIA, []),
        ADCSSubsystem(sensors=[], state_machine=machine),
    )
    return satellite, (constant, own_inertia, default_model, augmented)


def _table():
    satellite, estimators = _satellite()
    runtime = prepare_runtime(
        satellite,
        Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
    )
    table, _ = build_estimator_table(satellite.adcs, runtime.inertia)
    rows = [table.objects.index(e) for e in estimators]
    return satellite, runtime, table, rows


def test_each_row_carries_the_model_of_its_own_estimator() -> None:
    satellite, runtime, table, rows = _table()
    models = table.build_models(satellite, runtime)
    assert len(models) == len(table.kinds)
    constant, own, default, augmented = (models[r] for r in rows)
    # Only row 0 and the constant-rate filter omit the dynamics model.
    assert models[0][0][0] == 0
    assert constant[0][0] == 0
    assert augmented[0][0] == 1 and augmented[0][1] == 0
    np.testing.assert_array_equal(augmented[1], SATELLITE_INERTIA)
    # The others use dynamics, each with its own inertia and torques.
    assert own[0][0] == 1 and own[0][1] == GRAVITY_GRADIENT_BIT | DRAG_BIT
    np.testing.assert_array_equal(own[1], FILTER_INERTIA)
    assert default[0][0] == 1 and default[0][1] == 0
    np.testing.assert_array_equal(default[1], SATELLITE_INERTIA)
    # The remembered inputs are not shared between entries.
    assert own[14] is not default[14]
    assert not np.shares_memory(own[14], default[14])


def test_runtime_row_models_follow_the_table_order() -> None:
    satellite, runtime, table, rows = _table()
    est_rt = table.to_runtime(table.build_models(satellite, runtime))
    assert len(est_rt.models) == len(est_rt.kinds)
    np.testing.assert_array_equal(est_rt.models[rows[1]][1], FILTER_INERTIA)
    np.testing.assert_array_equal(est_rt.models[rows[2]][1], SATELLITE_INERTIA)
    # Without models the table falls back to constant-rate placeholders.
    bare = table.to_runtime()
    assert all(model[0][0] == 0 for model in bare.models)


def test_loading_a_row_clears_the_inputs_its_model_remembers() -> None:
    satellite, runtime, table, rows = _table()
    est_rt = table.to_runtime(table.build_models(satellite, runtime))
    live = table.allocate_live()
    work = new_estimator_work()
    own, default = rows[1], rows[2]
    switch_estimator(own, 1, True, work, est_rt, live)
    est_rt.models[own][14][:] = 7.0
    est_rt.models[default][14][:] = 5.0
    # Switching to another row leaves the old row's memory alone and clears the new one.
    switch_estimator(default, 2, False, work, est_rt, live)
    assert np.all(est_rt.models[default][14] == 0.0)
    assert np.all(est_rt.models[own][14] == 7.0)
    # A reset on a mode change reloads the same row and clears it again.
    est_rt.models[default][14][:] = 5.0
    switch_estimator(default, 3, True, work, est_rt, live)
    assert np.all(est_rt.models[default][14] == 0.0)
