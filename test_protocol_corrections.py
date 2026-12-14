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
from squidasm.run.stack.config import HeraldedLinkConfig, LinkConfig, StackNetworkConfig
from squidasm.run.stack.run import run

CONFIG = str(Path(__file__).parent / "config/generic_config.yaml")


def _run(alice, bob, num_times, config=None):
    results, _ = run(config=config or StackNetworkConfig.from_file(CONFIG),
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


def test_three_qubit_line_needs_adaptive_sign_flip():
    """Angles (-pi/4, 0, pi/4) on a 3-node line cancel, so the output is always 0, but only if Alice
    sends (-1)^s1 * phi_2 for the last node. Grover cannot check this: its angles are 0 or pi, which
    a sign flip leaves unchanged (mod 2*pi)."""
    graph = nx.path_graph(3)
    phi = [-math.pi / 4, 0.0, math.pi / 4]
    dependencies, _ = get_dependencies(graph, phi, {0}, {2})
    alice = ClientProgram(3, phi, False, 0, None, None, dependencies, graph, {2}, seed=1)
    results = _run(alice, ServerProgram(graph), num_times=60)
    # both branches must occur, otherwise the sign flip was never exercised
    assert {result["signals"][1] for result in results} == {0, 1}
    assert [result["measurement_outcome"] for result in results] == ["0"] * 60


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


def test_heralded_pairs_are_corrected():
    """A heralded link delivers Psi+ or Psi- at random. Without a correction on every single pair, Grover
    drops to random guessing even on a noiseless link."""
    graph, inputs, outputs = gs.grover_4_element()
    phi = list(gs.GROVER_4_ELEMENT_ANGLES["10"])
    dependencies, _ = get_dependencies(graph, phi, inputs, outputs)
    config = StackNetworkConfig.from_file(CONFIG)
    noiseless = HeraldedLinkConfig(length=1.0, p_loss_init=0.5, p_loss_length=0.25, visibility=1.0)
    config.links = [LinkConfig(stack1="client", stack2="server", typ="heralded", cfg=noiseless)]
    alice = ClientProgram(len(graph), phi, False, 0, None, None, dependencies, graph, outputs, seed=1)
    results = _run(alice, ServerProgram(graph), num_times=20, config=config)
    assert [result["measurement_outcome"] for result in results] == ["10"] * 20
