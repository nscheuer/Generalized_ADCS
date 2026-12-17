"""Keep the simulation-loop walkthrough and both diagram themes tied to source."""

import ast
import re
from pathlib import Path
from xml.etree import ElementTree

import pytest

ROOT = Path(__file__).resolve().parents[4]
DOCS = ROOT / "docs"
CALL = re.compile(r"\b([a-z_]\w*)\(\)")


def test_start_here_source_map() -> None:
    page = (DOCS / "source/start_here.md").read_text(encoding="utf-8")
    paths = re.findall(r"`((?:python|cpp|rust|shared)/[^`\s]+)`", page)
    assert {path.split("/")[0] for path in paths} == {"python", "cpp", "rust", "shared"}
    for path in paths:
        assert (ROOT / "GenADCS/backends" / path).is_file(), path


def test_loop_helpers_exist() -> None:
    backend = ROOT / "GenADCS/backends/python"
    modules = (
        "simulate.py",
        "propagation/_control_loop.py",
        "propagation/coupled_propagators/_estimator_tick.py",
        "hardware/ADCS_subsystem/controllers/runtime.py",
        "hardware/ADCS_subsystem/estimator/orbit_estimator/runtime.py",
        "hardware/ADCS_subsystem/sensors/sensor_sampling.py",
        "hardware/ADCS_subsystem/state_machine.py",
        "hardware/OBC_subsystem/runtime.py",
    )
    defined = {
        node.name
        for module in modules
        for node in ast.parse((backend / module).read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef)
    }
    page = (DOCS / "source/learning_genadcs/simulation_loop.md").read_text(encoding="utf-8")
    calls = set(CALL.findall(page))
    calls.update(CALL.findall((DOCS / "source/start_here.md").read_text(encoding="utf-8")))
    calls.update(re.findall(r"^\| `(\w+)` \|", page, re.MULTILINE))
    for path in (DOCS / "diagrams").glob("simulation_loop*.puml"):
        calls.update(CALL.findall(path.read_text(encoding="utf-8")))
    assert calls
    assert not calls - defined


@pytest.mark.parametrize("diagram", ["simulation_loop", "simulation_loop_detailed"])
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_rendered_loop_calls_match_source(diagram: str, theme: str) -> None:
    source = (DOCS / "diagrams" / f"{diagram}.puml").read_text(encoding="utf-8")
    svg = DOCS / "source/_static/diagrams" / f"{diagram}-{theme}.svg"
    visible = " ".join(ElementTree.parse(svg).getroot().itertext())
    assert set(CALL.findall(visible)) == set(CALL.findall(source))
