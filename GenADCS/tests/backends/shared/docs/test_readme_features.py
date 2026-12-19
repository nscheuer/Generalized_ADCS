"""The README feature table must cover every registered built-in class.

The table is prose, so ``COVERED`` maps each class to the phrase that stands
for it. Registering a class without a phrase, or dropping a phrase from the
README, fails here.
"""

import re
from collections.abc import Iterable

import pytest

from docs import generate_python_api as generator
from GenADCS.backends.python.hardware.ADCS_subsystem import actuators, controllers, estimator
from GenADCS.backends.shared import goal_records, sensor_records

README = generator.ROOT / "README.md"

# Table row -> registered class -> phrase of that row which covers the class.
# Several classes may share one phrase.
COVERED: dict[str, dict[str, str]] = {
    "Sensors": {
        "Gyroscope": "gyroscope",
        "Magnetometer": "magnetometer",
        "Accelerometer": "accelerometer",
        "AutonomousStarTracker": "star tracker",
        "CoarseSunSensor": "coarse and fine sun sensors",
        "FineSunSensor": "coarse and fine sun sensors",
        "FineEarthSensor": "fine Earth sensor",
        "GNSS": "GNSS",
    },
    "Actuators": {
        "ReactionWheel": "reaction wheels",
        "Magnetorquer": "magnetorquers",
        "Thruster": "on/off thrusters",
    },
    "Estimators": {
        "AttitudeEKF": "EKF",
        "AttitudeMEKF": "MEKF",
        "AttitudeSequentialUKF": "sequential UKF",
        "AttitudeSequentialSRUKF": "sequential square-root UKF",
        "AttitudeBatchedUKF": "batched UKF",
        "AugmentedAttitudeMEKF": "augmented MEKF, UKF and square-root UKF",
        "AugmentedAttitudeUKF": "augmented MEKF, UKF and square-root UKF",
        "AugmentedAttitudeSRUKF": "augmented MEKF, UKF and square-root UKF",
        "AttitudeTRIAD": "TRIAD",
        "AttitudeQUEST": "QUEST",
        "AttitudeREQUEST": "REQUEST",
        "OrbitEKF": "orbit EKF",
        "OrbitGNSS": "GNSS orbit fix",
    },
    "Control": {
        "BDot": "B-dot",
        "BCross": "B-cross",
        "MagSpin": "MagSpin",
        "Lovera": "Lovera",
        "Wisniewski": "Wisniewski",
        "WisniewskiPD": "WisniewskiPD",
        "AttitudeController": "AttitudeController",
        "QuaternionPD": "QuaternionPD and MRPFeedbackLinearized feedback",
        "MRPFeedbackLinearized": "QuaternionPD and MRPFeedbackLinearized feedback",
        "Passthrough": "feedforward",
        "L2Allocator": "L2, L∞, LP and QP allocation",
        "LInfinityAllocator": "L2, L∞, LP and QP allocation",
        "LPAllocator": "L2, L∞, LP and QP allocation",
        "QPAllocator": "L2, L∞, LP and QP allocation",
        "HoganSchaubManagement": "Hogan–Schaub momentum desaturation",
    },
    "Goals": {
        "SunGoal": "Sun",
        "NadirGoal": "nadir",
        "ZenithGoal": "zenith",
        "VelocityGoal": "velocity",
        "AlongTrackGoal": "along- and cross-track",
        "CrossTrackGoal": "along- and cross-track",
        "BFieldGoal": "parallel, antiparallel or perpendicular to the magnetic field",
        "AntiBFieldGoal": "parallel, antiparallel or perpendicular to the magnetic field",
        "PerpBFieldGoal": "parallel, antiparallel or perpendicular to the magnetic field",
        "CoordinateGoal": "ground coordinate with or without forward motion compensation",
        "CoordinateFMCGoal": "ground coordinate with or without forward motion compensation",
        "QuaternionGoal": "quaternion",
        "VectorGoal": "vector",
        "TwoVectorGoal": "two-vector",
        "AngularRateGoal": "angular rate",
    },
}

# Names the table leaves out on purpose: the "do nothing" choices, abstract
# interfaces, result and input types, and the Python-only custom hooks, which
# have their own "Custom estimators" and "Custom control" rows.
NOT_LISTED: dict[str, set[str]] = {
    "Estimators": {
        "AttitudeEstimator",
        "AttitudeEstimate",
        "OrbitEstimator",
        "OrbitEstimate",
        "EstimateHandoffReport",
        "EstimatorInput",
        "CustomEstimator",
    },
    "Control": {
        "NoController",
        "NoDesaturation",
        "Controller",
        "Feedforward",
        "Feedback",
        "Allocator",
        "Desaturation",
        "ControllerInput",
        "CustomController",
        "PointingKind",
        "PointingReference",
    },
    "Goals": {"NoGoal"},
}


def registered() -> dict[str, list[str]]:
    """Class names per table row, read from the registries and package exports."""
    return {
        "Sensors": [spec.name for spec in sensor_records.SPECS.values()],
        "Actuators": [
            name
            for name, obj in vars(actuators).items()
            if isinstance(obj, type) and obj.__module__.startswith(actuators.__name__ + ".")
        ],
        "Estimators": list(estimator.__all__),
        "Control": list(controllers.__all__),
        "Goals": [spec.name for spec in goal_records.SPECS.values()],
    }


def normalise(text: str) -> str:
    return " ".join(text.split()).casefold()


def feature_rows(readme: str) -> dict[str, str]:
    """Rows of the table headed ``| Area | Included |``: area -> normalised text."""
    rows: dict[str, str] = {}
    inside = False
    for line in readme.splitlines():
        if not line.startswith("|"):
            if inside:
                break
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[:2] == ["Area", "Included"]:
            inside = True
        elif inside and len(cells) >= 2:
            rows[cells[0].strip("*")] = normalise(cells[1])
    return rows


def missing_phrases(row: str, phrases: Iterable[str]) -> list[str]:
    """Phrases without a place of their own in ``row``.

    Each phrase must match whole words, and longer phrases take their text
    first. "EKF" is therefore not satisfied by "MEKF" or by "orbit EKF", nor
    "vector" by "two-vector".
    """
    missing: list[str] = []
    for phrase in sorted(set(phrases), key=lambda p: (-len(p), p)):
        match = re.search(rf"(?<!\w){re.escape(normalise(phrase))}(?!\w)", row)
        if match is None:
            missing.append(phrase)
        else:
            row = row[: match.start()] + "#" * len(match.group()) + row[match.end() :]
    return missing


def problems(readme: str) -> list[str]:
    """Every disagreement between the registries, the map above and the README table."""
    rows = feature_rows(readme)
    found: list[str] = []
    for area, names in registered().items():
        covered, skipped = COVERED[area], NOT_LISTED.get(area, set[str]())
        for name in names:
            if name not in covered and name not in skipped:
                found.append(
                    f"{name} is registered but the README does not list it: add it to the "
                    f"{area!r} row of the feature table in README.md and to COVERED[{area!r}] "
                    f"in {__name__.rpartition('.')[2]}.py"
                )
        for name in sorted((covered.keys() | skipped) - set(names)):
            found.append(
                f"{name} is in the {area!r} map of {__name__.rpartition('.')[2]}.py but is "
                "no longer registered: remove it there and from the README row"
            )
        if area not in rows:
            found.append(f"the README feature table has no {area!r} row")
            continue
        for phrase in missing_phrases(rows[area], covered.values()):
            classes = ", ".join(sorted(name for name in covered if covered[name] == phrase))
            found.append(f"the README {area!r} row does not say {phrase!r}, which covers {classes}")
    return found


def test_readme_feature_table_covers_every_registered_class() -> None:
    found = problems(README.read_text(encoding="utf-8"))
    assert not found, "\n".join(found)


def test_new_registered_class_is_reported_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    readme = README.read_text(encoding="utf-8")
    spec = goal_records.GoalSpec("OrbitNormalGoal", goal_records.Pointing)
    monkeypatch.setitem(goal_records.SPECS, max(goal_records.SPECS) + 1, spec)
    monkeypatch.setattr(controllers, "__all__", [*controllers.__all__, "SlidingModeFeedback"])
    monkeypatch.setattr(estimator, "__all__", [*estimator.__all__, "AttitudeCubatureKF"])
    found = problems(readme)
    assert len(found) == 3
    for name, area in (
        ("OrbitNormalGoal", "Goals"),
        ("SlidingModeFeedback", "Control"),
        ("AttitudeCubatureKF", "Estimators"),
    ):
        (message,) = [line for line in found if line.startswith(name + " ")]
        assert f"add it to the {area!r} row" in message
        assert f"COVERED[{area!r}]" in message


@pytest.mark.parametrize(
    ("area", "removed", "classes"),
    [
        ("Goals", "zenith, ", "ZenithGoal"),
        ("Goals", "antiparallel or ", "AntiBFieldGoal, BFieldGoal, PerpBFieldGoal"),
        ("Goals", " vector,", "VectorGoal"),
        ("Estimators", " EKF,", "AttitudeEKF"),
        ("Estimators", " QUEST,", "AttitudeQUEST"),
        ("Control", " Wisniewski,", "Wisniewski"),
        ("Control", " LP and", "L2Allocator, LInfinityAllocator, LPAllocator, QPAllocator"),
        ("Sensors", "accelerometer, ", "Accelerometer"),
        ("Actuators", "magnetorquers, ", "Magnetorquer"),
    ],
)
def test_phrase_dropped_from_the_readme_is_reported(area: str, removed: str, classes: str) -> None:
    lines = README.read_text(encoding="utf-8").splitlines()
    (index,) = [i for i, line in enumerate(lines) if line.startswith(f"| **{area}** |")]
    assert lines[index].count(removed) == 1
    lines[index] = lines[index].replace(removed, "")
    (message,) = problems("\n".join(lines))
    assert message.startswith(f"the README {area!r} row does not say ")
    assert message.endswith(f"which covers {classes}")


def test_map_entry_for_an_unregistered_class_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    readme = README.read_text(encoding="utf-8")
    kind = next(k for k, spec in goal_records.SPECS.items() if spec.name == "ZenithGoal")
    monkeypatch.delitem(goal_records.SPECS, kind)
    (message,) = problems(readme)
    assert message.startswith("ZenithGoal is in the 'Goals' map")
    assert "no longer registered" in message


def test_missing_row_is_reported() -> None:
    readme = README.read_text(encoding="utf-8").replace("| **Goals** |", "| **Pointing** |")
    assert problems(readme) == ["the README feature table has no 'Goals' row"]
