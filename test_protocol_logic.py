"""Regression tests for the corrected entanglement-based UBQC protocol (no NetSquid required).

They exercise the exact gate recipes and classical client logic used by client_program.py and
server_program.py (protocol_logic) through an independent statevector model (ideal_emulator), and
compare against an unblinded MBQC reference. Each test guards against a defect found in the
thesis-era implementation (commit a8b1b32):
  * Z-basis remote preparation (Bob received |m>, theta had no effect)        -> test_rsp_*
  * H Rz(delta) H measurement (YZ plane instead of XY plane)                  -> test_bob_measurement_*
  * no graph entanglement; output was a classical parity of the angles        -> test_*signals*, test_no_cz_*
  * theta missing from delta                                                  -> test_non_clifford_*
  * raw float angle messages (0 vs 2*pi leaked the oracle)                    -> test_delta_*
  * |+> inputs on the G&D 10-node graph cannot implement Grover               -> test_grover_*
Run:  python -m pytest test_protocol_logic.py
"""
import itertools
import math
import random

import networkx as nx
import numpy as np
import pytest

import graph_state as gs
import ideal_emulator as em
import protocol_logic as pl
from flow import get_dependencies

PI = math.pi
TAGS = list(gs.GROVER_4_ELEMENT_ANGLES)


@pytest.fixture(scope="module")
def grover():
    G, I, O = gs.grover_4_element()
    deps = {tag: get_dependencies(G, phi, I, O)[0] for tag, phi in gs.GROVER_4_ELEMENT_ANGLES.items()}
    return G, I, O, deps


# --- remote state preparation and measurement basis -------------------------------------------

@pytest.mark.parametrize("theta_label", range(8))
@pytest.mark.parametrize("m", [0, 1])
def test_rsp_regular_node_prepares_equatorial_state(theta_label, m):
    gates = pl.alice_preparation_gates(theta_label)
    _, bob = em.remote_state_preparation(gates, random.Random(0), force_outcome=m)
    target = em.plus(pl.label_to_angle(theta_label) + m * PI)
    assert abs(np.vdot(target, bob)) ** 2 == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("m", [0, 1])
def test_rsp_zero_state_input_prepares_computational_state(m):
    _, bob = em.remote_state_preparation(pl.alice_preparation_gates(5, zero_state_input=True),
                                         random.Random(0), force_outcome=m)
    assert abs(bob[m]) ** 2 == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("delta_label", range(8))
def test_bob_measurement_is_xy_plane(delta_label):
    u = np.eye(2, dtype=complex)
    for g in pl.bob_measurement_gates(delta_label):
        u = em.gate_matrix(g) @ u
    observable = u.conj().T @ em.Z @ u
    d = pl.label_to_angle(delta_label)
    expected = math.cos(d) * em.X + math.sin(d) * np.array([[0, -1j], [1j, 0]])
    assert np.allclose(observable, expected)
    # outcome 0 <-> |+_delta>
    assert abs((u @ em.plus(d))[0]) ** 2 == pytest.approx(1.0)


# --- dependencies and inputs --------------------------------------------------------------------

def test_dependencies_match_hand_derived_flow(grover):
    _, _, _, deps = grover
    expected = {0: ([], []), 1: ([], []), 2: ([1], []), 3: ([0], []), 4: ([0, 2], []), 5: ([1, 3], []),
                6: ([1, 4], []), 7: ([0, 5], []), 8: ([1, 3, 7], [2, 5, 6]), 9: ([0, 2, 6], [3, 4, 7])}
    for tag in TAGS:
        got = {k: (sorted(v["s"]), sorted(v["t"])) for k, v in deps[tag].items()}
        assert got == expected


def test_grover_graph_declares_zero_state_inputs(grover):
    G, I, _, _ = grover
    assert G.graph["zero_state_inputs"] == I == {0, 1}


@pytest.mark.parametrize("tag", TAGS)
def test_grover_reference_needs_zero_state_inputs(grover, tag):
    G, I, O, _ = grover
    phi = gs.GROVER_4_ELEMENT_ANGLES[tag]
    assert em.reference_distribution(G, phi, gs.GROVER_4_ELEMENT_FLOW, O, zero_state_inputs=I) == {tag: 1.0}
    uniform = em.reference_distribution(G, phi, gs.GROVER_4_ELEMENT_FLOW, O)
    assert all(p == pytest.approx(0.25) for p in uniform.values()) and len(uniform) == 4


# --- end-to-end blind protocol ------------------------------------------------------------------

@pytest.mark.parametrize("tag", TAGS)
def test_grover_blind_protocol_returns_marked_element(grover, tag):
    G, I, O, deps = grover
    rng = random.Random(1000 + TAGS.index(tag))
    outcomes = [em.run_protocol(G, gs.GROVER_4_ELEMENT_ANGLES[tag], deps[tag], O, rng,
                                zero_state_inputs=I)["outcome"] for _ in range(150)]
    assert set(outcomes) == {tag}


@pytest.mark.parametrize("tag", TAGS)
def test_grover_intermediate_signals_are_random(grover, tag):
    """Genuine MBQC on a graph state: each non-output outcome is uniformly random. The thesis-era
    code (and a CZ-free run) produced deterministic signals even though the output was 'correct'."""
    G, I, O, deps = grover
    rng = random.Random(2000 + TAGS.index(tag))
    runs = [em.run_protocol(G, gs.GROVER_4_ELEMENT_ANGLES[tag], deps[tag], O, rng, zero_state_inputs=I)
            for _ in range(400)]
    for node in range(8):
        freq = np.mean([r["signals"][node] for r in runs])
        assert 0.38 < freq < 0.62, f"signal s_{node} not random: mean {freq}"


def test_no_cz_ablation_is_detected_by_signal_statistics(grover):
    """Without CZ the Clifford Grover output can still look 'correct', so success rate alone is not
    evidence of MBQC. The intermediate-signal statistics expose the missing entanglement."""
    G, I, O, deps = grover
    tag = "10"
    rng = random.Random(3)
    runs = [em.run_protocol(G, gs.GROVER_4_ELEMENT_ANGLES[tag], deps[tag], O, rng,
                            zero_state_inputs=I, entangle=False) for _ in range(200)]
    constant = {n for n in range(8) if len({r["signals"][n] for r in runs}) == 1}
    # Nodes 2 and 3 stay random only because the |0>-input byproduct correction is applied although no
    # CZ propagated it; nodes 4..7 become deterministic, unlike in genuine MBQC (see test above).
    assert set(range(4, 8)) <= constant


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_non_clifford_pattern_matches_reference(grover, seed):
    """Random pi/4-multiple angles: the blind protocol must reproduce the unblinded MBQC output
    distribution. Fails if theta is dropped from delta or the RSP/measurement bases are wrong."""
    G, I, O, _ = grover
    rng = random.Random(seed)
    phi = [0.0, 0.0] + [rng.randrange(8) * PI / 4 for _ in range(8)]
    deps = get_dependencies(G, phi, I, O)[0]
    ref = em.reference_distribution(G, phi, gs.GROVER_4_ELEMENT_FLOW, O, zero_state_inputs=I)
    samples = [em.run_protocol(G, phi, deps, O, rng, zero_state_inputs=I)["outcome"] for _ in range(3000)]
    assert em.total_variation(em.empirical_distribution(samples), ref) < 0.05


def test_single_node_rotation_matches_reference():
    """Isolated |+> node, phi = pi/4: P(s=0) = cos^2(pi/8) for every theta/r (no CZ involved)."""
    G = nx.empty_graph(1)
    rng = random.Random(5)
    deps = {0: {"s": set(), "t": set()}}
    samples = [em.run_protocol(G, [PI / 4], deps, [0], rng)["outcome"] for _ in range(4000)]
    assert np.mean([s == "0" for s in samples]) == pytest.approx(math.cos(PI / 8) ** 2, abs=0.025)


# --- what the server sees -------------------------------------------------------------------------

@pytest.mark.parametrize("phi_prime", range(8))
def test_delta_label_uniform_for_regular_nodes(phi_prime):
    """For fresh uniform theta, r and any m, delta is uniform over all 8 labels, whatever phi' is."""
    counts = {k: 0 for k in range(8)}
    for theta, m, r in itertools.product(range(8), (0, 1), (0, 1)):
        counts[pl.delta_label(phi_prime, theta, m, r)] += 1
    assert set(counts.values()) == {4}


@pytest.mark.parametrize("phi_prime", [0, 4])
def test_delta_label_uniform_for_zero_state_inputs(phi_prime):
    counts = {}
    for m, r in itertools.product((0, 1), (0, 1)):
        d = pl.delta_label(phi_prime, 3, m, r, zero_state_input=True)
        counts[d] = counts.get(d, 0) + 1
    assert counts == {0: 2, 4: 2}


def test_delta_messages_are_canonical_and_oracle_independent(grover):
    G, I, O, deps = grover
    rng = random.Random(7)
    per_tag = {}
    for tag in TAGS:
        sent = [em.run_protocol(G, gs.GROVER_4_ELEMENT_ANGLES[tag], deps[tag], O, rng,
                                zero_state_inputs=I)["deltas"] for _ in range(300)]
        assert all(isinstance(d, int) and 0 <= d < 8 for run in sent for d in run)
        per_tag[tag] = [{d for run in sent for d in (run[n],)} for n in range(10)]
    # same message support for every oracle: inputs {0,4}, all other nodes all 8 labels
    for tag in TAGS:
        assert per_tag[tag][:2] == [{0, 4}, {0, 4}]
        assert all(s == set(range(8)) for s in per_tag[tag][2:])


# --- client bookkeeping -------------------------------------------------------------------------

def test_fresh_keys_per_run():
    rng = random.Random(9)
    keys = [tuple(map(tuple, pl.draw_keys(rng, 10))) for _ in range(20)]
    assert len(set(keys)) == 20


def test_angle_to_label_rejects_non_ubqc_angles():
    assert pl.angle_to_label(-PI) == 4 and pl.angle_to_label(2 * PI) == 0
    with pytest.raises(ValueError):
        pl.angle_to_label(0.1)


def test_measurement_order_violation_raises():
    client = pl.ClientState([0.0, 0.0], {0: {"s": {1}, "t": set()}, 1: {"s": set(), "t": set()}},
                            {0: [1], 1: [0]}, [0, 0], [0, 0])
    client.set_preparation_outcomes([0, 0])
    with pytest.raises(RuntimeError):
        client.next_delta(0)
