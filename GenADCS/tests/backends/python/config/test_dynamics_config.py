"""Contract tests for DynamicsConfig's force and torque collections."""

import pytest

from GenADCS.backends.python.config import DynamicsConfig


def test_defaults_create_independent_empty_collections() -> None:
    first = DynamicsConfig()
    second = DynamicsConfig()

    assert first.forces == ()
    assert first.torques == ()

    first.forces = ["drag"]
    first.torques = ["magnetic"]
    assert second.forces == ()
    assert second.torques == ()


def test_positional_and_keyword_construction_store_tuples_of_the_same_models() -> None:
    forces = [object(), object()]
    torques = [object()]

    positional = DynamicsConfig(forces, torques)
    keyword = DynamicsConfig(torques=torques, forces=forces)

    assert positional.forces == tuple(forces)
    assert positional.torques == tuple(torques)
    assert all(a is b for a, b in zip(keyword.forces, forces))
    assert positional == keyword
    # Changing the source list afterwards does not reach the configuration.
    forces.append(object())
    assert len(positional.forces) == 2


def test_collections_are_read_only_and_fields_are_reassignable() -> None:
    force = object()
    torque = object()
    config = DynamicsConfig()

    with pytest.raises(AttributeError):
        config.forces.append(force)  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        config.torques.append(torque)  # type: ignore[attr-defined]

    config.forces = [force]
    config.torques = [*config.torques, torque]
    assert config.forces == (force,)
    assert config.torques == (torque,)


def test_repr_equality_and_slots_follow_dataclass_contract() -> None:
    first = DynamicsConfig(forces=["drag"], torques=["gravity-gradient"])
    equal = DynamicsConfig(forces=["drag"], torques=["gravity-gradient"])
    different = DynamicsConfig(forces=["drag"], torques=[])

    assert first == equal
    assert first != different
    assert "DynamicsConfig" in repr(first)
    assert "forces=('drag',)" in repr(first)
    with pytest.raises(AttributeError):
        first.extra = "not a declared field"


@pytest.mark.parametrize("forces, torques", [(None, []), ([], None), (None, None)])
def test_none_means_no_models(forces: object, torques: object) -> None:
    """``None`` stores an empty tuple, as on the Rust backend."""
    config = DynamicsConfig(forces=forces, torques=torques)  # type: ignore[arg-type]
    assert config.forces == ()
    assert config.torques == ()


def test_pickle_copy_and_replace_keep_tuples() -> None:
    import copy
    import pickle
    from dataclasses import replace

    config = DynamicsConfig(forces=["drag"], torques=["gravity-gradient"])
    for clone in (
        pickle.loads(pickle.dumps(config)),
        copy.copy(config),
        copy.deepcopy(config),
    ):
        assert clone == config
        assert isinstance(clone.forces, tuple) and isinstance(clone.torques, tuple)
    replaced = replace(config, torques=["srp"])
    assert replaced.torques == ("srp",)
    assert replaced.forces == ("drag",)
