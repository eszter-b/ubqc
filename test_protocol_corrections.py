"""End-to-end SquidASM regression checks for the corrected protocol (require NetSquid).

The NetSquid-free checks of the same logic live in test_protocol_logic.py.
Run:  python -m pytest test_protocol_corrections.py
"""
import math
from pathlib import Path

import networkx as nx
import pytest

pytest.importorskip("netsquid")

import graph_state as gs
from client_program import ClientProgram
from flow import get_dependencies
from server_program import ServerProgram
from squidasm.run.stack.config import StackNetworkConfig
from squidasm.run.stack.run import run

CONFIG = str(Path(__file__).parent / "config/generic_config.yaml")


def _run(alice, bob, num_times):
    results, _ = run(config=StackNetworkConfig.from_file(CONFIG),
                     programs={"client": alice, "server": bob}, num_times=num_times)
    return results


@pytest.mark.parametrize("theta", [i * math.pi / 4 for i in range(8)])
@pytest.mark.parametrize("mask", [0, 1])
def test_preparation_and_measurement_compensate_phase(theta, mask):
    graph = nx.empty_graph(1)
    alice = ClientProgram(1, [0.0], False, 0, [theta], [mask],
                          {0: {"s": [], "t": []}}, graph, {0})
    results = _run(alice, ServerProgram(graph), num_times=4)
    assert [result["measurement_outcome"] for result in results] == ["0"] * 4


def test_two_qubit_graph_has_yy_correlations():
    """<Y Y> = +1 on a 2-node graph state; this is impossible without genuine CZ entanglement."""
    graph = nx.path_graph(2)
    dependencies = {0: {"s": [], "t": []}, 1: {"s": [], "t": [0]}}
    alice = ClientProgram(2, [math.pi / 2, math.pi / 2], False, 0, None, None,
                          dependencies, graph, {1}, seed=1)
    results = _run(alice, ServerProgram(graph), num_times=12)
    assert [result["measurement_outcome"] for result in results] == ["0"] * 12


@pytest.mark.parametrize("tag", list(gs.GROVER_4_ELEMENT_ANGLES))
def test_grover_returns_marked_element_with_random_signals(tag):
    G, I, O = gs.grover_4_element()
    phi = gs.GROVER_4_ELEMENT_ANGLES[tag]
    deps, _ = get_dependencies(G, phi, I, O)
    alice = ClientProgram(len(G.nodes), phi, False, 0, None, None, deps, G, O, seed=42)
    results = _run(alice, ServerProgram(G), num_times=30)
    assert {r["measurement_outcome"] for r in results} == {tag}
    # genuine MBQC: intermediate outcomes vary between runs (the thesis-era code made them constant)
    varying = [n for n in range(8) if len({r["signals"][n] for r in results}) == 2]
    assert len(varying) >= 6
