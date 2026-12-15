"""Configuration trees and their HDF5 form.

The configuration of a run is a tree: dictionaries with text keys, lists, and
leaves that are ``None``, ``bool``, ``int``, ``float``, ``str`` or a NumPy
array. :func:`write_tree` stores it with HDF5's own objects and
:func:`read_tree` gives back an equal tree, so nothing in the file is a
serialized document:

==================  ===========================================================
tree value          HDF5 object
==================  ===========================================================
dictionary          group
``bool``            attribute, HDF5 enum (NumPy ``bool``)
``int``             attribute, 64-bit integer (unsigned above ``2**63 - 1``)
``float``           attribute, IEEE-754 binary64 (``inf``, ``nan``, ``-0.0`` kept)
``str``             attribute, variable-length UTF-8 string
``None``            attribute with an empty dataspace
NumPy array         dataset of the array's dtype and shape
list of numbers     1-D dataset with the attribute ``list`` set (also for a
                    list of only ``bool`` or only ``str``)
other list          group with the attribute ``list_length`` and one member per
                    item, named by its position (``000000``, ``000001``, ...)
==================  ===========================================================

Floats are stored in binary, so every value reads back with the same bits.
"""

from __future__ import annotations

import json
import math
import struct
from typing import Any

import numpy as np

__all__ = ["TreeError", "canonical", "check_tree", "read_tree", "write_tree"]

_LIST = "list"
_LIST_LENGTH = "list_length"
_RESERVED = frozenset({_LIST, _LIST_LENGTH})
_ARRAY_KINDS = frozenset("biuf")
_INT64_MAX = 2**63 - 1
_UINT64_MAX = 2**64 - 1


class TreeError(TypeError):
    """A value that a configuration tree cannot hold."""


def _is_int(value) -> bool:
    return type(value) is int


def _list_kind(items: list) -> str | None:
    """``"float"``, ``"int"``, ``"bool"`` or ``"str"`` for a nonempty uniform list."""
    if not items:
        return None
    for kind, cls in (("float", float), ("int", int), ("bool", bool), ("str", str)):
        if all(type(item) is cls for item in items):
            if kind == "int" and not all(-_INT64_MAX - 1 <= item <= _INT64_MAX for item in items):
                return None
            return kind
    return None


def check_tree(tree, path: str = "configuration") -> None:
    """Raise :class:`TreeError` naming the first value that cannot be stored."""
    if tree is None or type(tree) in (bool, float, str):
        return
    if _is_int(tree):
        if not -_INT64_MAX - 1 <= tree <= _UINT64_MAX:
            raise TreeError(f"{path}: the integer {tree} does not fit in 64 bits")
        return
    if isinstance(tree, np.ndarray):
        if tree.dtype.kind not in _ARRAY_KINDS:
            raise TreeError(f"{path}: an array of dtype {tree.dtype} cannot be stored")
        return
    if type(tree) is list:
        for index, item in enumerate(tree):
            check_tree(item, f"{path}[{index}]")
        return
    if type(tree) is dict:
        for key, value in tree.items():
            if type(key) is not str or not key or "/" in key or key == "." or key in _RESERVED:
                raise TreeError(f"{path}: {key!r} cannot be used as a name")
            check_tree(value, f"{path}/{key}")
        return
    raise TreeError(f"{path}: a {type(tree).__name__} cannot be stored")


def _canonical(tree):
    if isinstance(tree, np.ndarray):
        return {"\0array": [tree.dtype.str, list(tree.shape), np.ascontiguousarray(tree).tobytes().hex()]}
    if type(tree) is float:
        return {"\0float": struct.pack(">d", tree).hex()} if not math.isfinite(tree) or tree == 0.0 else tree
    if type(tree) is list:
        return [_canonical(item) for item in tree]
    if type(tree) is dict:
        return {key: _canonical(value) for key, value in tree.items()}
    return tree


def canonical(tree) -> str:
    """Return a text that is equal for two trees exactly when they are equal bit for bit."""
    return json.dumps(_canonical(tree), sort_keys=True)


def _write_item(group, key: str, value) -> None:
    import h5py

    if value is None:
        group.attrs[key] = h5py.Empty("f")
    elif type(value) is bool:
        group.attrs[key] = np.bool_(value)
    elif _is_int(value):
        group.attrs[key] = np.uint64(value) if value > _INT64_MAX else np.int64(value)
    elif type(value) is float:
        group.attrs[key] = np.float64(value)
    elif type(value) is str:
        group.attrs.create(key, value, dtype=h5py.string_dtype("utf-8"))
    elif isinstance(value, np.ndarray):
        group.create_dataset(key, data=value)
    elif type(value) is list:
        kind = _list_kind(value)
        if kind is None:
            child = group.create_group(key)
            child.attrs[_LIST_LENGTH] = np.int64(len(value))
            for index, item in enumerate(value):
                _write_item(child, f"{index:06d}", item)
        else:
            data = (np.array(value, dtype=h5py.string_dtype("utf-8")) if kind == "str"
                    else np.array(value, dtype={"float": np.float64, "int": np.int64, "bool": np.bool_}[kind]))
            group.create_dataset(key, data=data).attrs[_LIST] = np.bool_(True)
    else:
        write_tree(group.create_group(key), value)


def write_tree(group, tree: dict) -> None:
    """Write the dictionary ``tree`` into the (empty) HDF5 ``group``."""
    check_tree(tree)
    if type(tree) is not dict:
        raise TreeError("a configuration is a dictionary")
    for key, value in tree.items():
        _write_item(group, key, value)


def _read_attribute(value):
    import h5py

    if isinstance(value, h5py.Empty):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (bytes, str)):
        return value.decode("utf-8") if isinstance(value, bytes) else str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TreeError(f"unexpected attribute value of type {type(value).__name__}")


def _read_dataset(dataset):
    if not dataset.attrs.get(_LIST, False):
        return dataset[...]
    if dataset.dtype.kind == "O":
        return [item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in dataset.asstr()[...]]
    return dataset[...].tolist()


def read_tree(group) -> dict | list:
    """Read the tree that :func:`write_tree` wrote into ``group``."""
    import h5py

    length = group.attrs.get(_LIST_LENGTH)
    items: dict[str, Any] = {key: _read_attribute(value) for key, value in group.attrs.items()
                             if key != _LIST_LENGTH}
    for key, child in group.items():
        items[key] = _read_dataset(child) if isinstance(child, h5py.Dataset) else read_tree(child)
    if length is None:
        return items
    names = [f"{index:06d}" for index in range(int(length))]
    if set(items) != set(names):
        raise TreeError(f"the list {group.name} does not hold its {int(length)} items")
    return [items[name] for name in names]
