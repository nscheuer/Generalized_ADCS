"""A wheel state created from rotor speeds and one from momenta replay identically."""

from pathlib import Path

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.shared.simulationresult.configuration import codecs


def _run(backend: str, kind: str) -> g.SimulationResult:
    wheel = g.ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.001, 0.001, 0.01)
    adcs = g.ADCSSubsystem(reaction_wheels=[wheel])
    h = np.array([0.002])
    if kind == "speed":
        internal = g.WheelMomentumState(adcs, wheel_speed=[2.0])
    elif kind == "momentum":
        internal = g.WheelMomentumState(wheel_momentum=h)
    else:
        internal = g.InternalState(wheel_momentum=h)
    state = g.State(
        g.AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        g.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2461000.5),
        internal,
    )
    return g.simulate(
        g.Satellite(g.SatelliteGeometry(3.0, np.eye(3)), adcs),
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        state,
        g.CoupledSolver(g.CoupledRK4Propagator(0.125), tf=0.25, progress=False),
        backend=backend,
        resultsformat=g.ResultsFormat(satellite_wheel_momenta=True),
    )


@pytest.mark.parametrize("backend", ["C", "Python", "Rust"])
@pytest.mark.parametrize("kind", ["speed", "momentum", "plain"])
def test_wheel_replay(backend: str, kind: str, tmp_path: Path) -> None:
    original = _run(backend, kind)
    loaded = g.SimulationResult.load(original.save(tmp_path / "wheel.h5"))
    for source in (original, loaded):
        for replay in (source.rerun(), source.rerun(backend=backend)):
            fields = replay.satellites["sat_000"].fields
            # h = rotor inertia * speed. No wheel torque is applied.
            np.testing.assert_array_equal(fields["satellite_wheel_momenta"][:, 0], 0.002)


def test_cpp_wheel_tag_conversion_still_checks_the_full_state() -> None:
    source = _run("C", "speed")
    assert source.configuration is not None
    block = source.configuration["states"][0]["internal"]
    rebuilt = source.to_inputs(backend="cpp")["state"]
    assert block["type"] == "WheelMomentumState"
    np.testing.assert_array_equal(rebuilt.internal.wheel_momentum, [0.002])

    block["type"] = "OtherState"
    with pytest.raises(codecs.CodecError, match="unknown internal state type"):
        source.to_inputs(backend="C")

    # Only the tag may differ. A change in the precision of the stored
    # momenta must still fail the bit-for-bit round trip.
    block["type"] = "WheelMomentumState"
    block["wheel_momentum"] = np.array([0.002], dtype=np.float32)
    with pytest.raises(codecs.CodecError, match="state cannot be rebuilt exactly"):
        source.to_inputs(backend="C")
