"""Independent ideal statevector model of the client/server protocol (no NetSquid needed).

It executes the *same* gate recipes and classical client logic as the SquidASM programs
(``protocol_logic``), but replaces the network by an explicit numpy simulation:
|Phi+> pairs, Alice's gates + Z measurement, Bob's CZ layer, Bob's gates + Z measurement.
It also provides an unblinded MBQC reference for checking correctness.
Conventions: Rz(a) = exp(-i a Z / 2) (NetSquid/NetQASM), qubit order = measurement order.
"""
from __future__ import annotations

import itertools
import random
from typing import Dict, Iterable, Optional

import networkx as nx
import numpy as np

import protocol_logic as pl

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)


def rz(angle: float) -> np.ndarray:
    return np.diag([np.exp(-1j * angle / 2), np.exp(1j * angle / 2)])


def plus(angle: float) -> np.ndarray:
    return np.array([1, np.exp(1j * angle)], dtype=complex) / np.sqrt(2)


def gate_matrix(gate) -> np.ndarray:
    name, label = gate
    if name == "rot_Z":
        return rz(pl.label_to_angle(label))
    if name == "H":
        return H
    raise ValueError(name)


class Register:
    def __init__(self, single_qubit_states):
        psi = np.array([1], dtype=complex)
        for s in single_qubit_states:
            psi = np.kron(psi, s)
        self.n = len(single_qubit_states)
        self.psi = psi.reshape([2] * self.n)

    def apply(self, u: np.ndarray, q: int) -> None:
        self.psi = np.moveaxis(np.tensordot(u, self.psi, axes=([1], [q])), 0, q)

    def cz(self, a: int, b: int) -> None:
        idx = [slice(None)] * self.n
        idx[a] = 1
        idx[b] = 1
        self.psi[tuple(idx)] *= -1

    def prob(self, q: int, b: int) -> float:
        return float(np.sum(np.abs(np.take(self.psi, b, axis=q)) ** 2))

    def project(self, q: int, b: int) -> float:
        p = self.prob(q, b)
        idx = [slice(None)] * self.n
        idx[q] = 1 - b
        self.psi[tuple(idx)] = 0
        if p > 1e-15:
            self.psi /= np.sqrt(p)
        return p

    def copy(self) -> "Register":
        other = Register.__new__(Register)
        other.n, other.psi = self.n, self.psi.copy()
        return other

    def measure(self, q: int, rng: random.Random) -> int:
        b = int(rng.random() < self.prob(q, 1))
        self.project(q, b)
        return b


def remote_state_preparation(gates, rng: random.Random, force_outcome: Optional[int] = None):
    """Simulate Alice's gates + Z measurement on |Phi+>; return (m, Bob's normalised state)."""
    pair = Register([np.array([1, 0], complex), np.array([1, 0], complex)])
    pair.psi = (np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)).reshape(2, 2)
    for g in gates:
        pair.apply(gate_matrix(g), 0)
    if force_outcome is None:
        m = pair.measure(0, rng)
    else:
        m = force_outcome
        if pair.project(0, m) < 1e-12:
            return m, None
    bob = np.take(pair.psi, m, axis=0)
    return m, bob / np.linalg.norm(bob)


def run_protocol(graph: nx.Graph, phi, dependencies, outputs: Iterable[int], rng: random.Random,
                 zero_state_inputs: Iterable[int] = (), entangle: bool = True, keys=None, return_state=False):
    """One run of the blind protocol; nodes are measured in order 0..n-1 (as the SquidASM programs do)."""
    n = graph.number_of_nodes()
    assert sorted(graph.nodes) == list(range(n))
    theta, r = keys if keys is not None else pl.draw_keys(rng, n)
    client = pl.ClientState(phi, dependencies, {v: list(graph.neighbors(v)) for v in graph.nodes},
                            theta, r, zero_state_inputs=zero_state_inputs)
    outcomes, states = [], []
    for v in range(n):
        m, bob = remote_state_preparation(client.preparation_gates(v), rng)
        outcomes.append(m)
        states.append(bob)
    client.set_preparation_outcomes(outcomes)
    reg = Register(states)
    if entangle:
        for a, b in graph.edges:
            reg.cz(a, b)
    sent = []
    for v in range(n):
        d = client.next_delta(v)
        sent.append(d)
        for g in pl.bob_measurement_gates(d):
            reg.apply(gate_matrix(g), v)
        client.record_outcome(v, reg.measure(v, rng))
    result = {"outcome": client.outcome_string(outputs), "signals": dict(client.signals), "deltas": sent}
    if return_state:
        result["client"] = client
    return result


def reference_distribution(graph: nx.Graph, phi, flow: Dict[int, int], outputs: Iterable[int],
                           zero_state_inputs: Iterable[int] = ()) -> Dict[str, float]:
    """Exact outcome distribution of UNBLINDED ideal MBQC: |0> or |+> inputs, CZ on edges, XY
    measurements of every node (in order 0..n-1) at flow-adapted angles; returns P(output bits).
    The flow is given explicitly, so this does not depend on graphix."""
    n = graph.number_of_nodes()
    zero = set(zero_state_inputs)
    s_dom = {v: set() for v in graph}
    t_dom = {v: set() for v in graph}
    for i, f in flow.items():
        s_dom[f] ^= {i}
        for k in graph.neighbors(f):
            if k != i:
                t_dom[k] ^= {i}
    probs: Dict[str, float] = {}

    def recurse(reg: Register, v: int, signals: Dict[int, int], p: float):
        if p < 1e-14:
            return
        if v == n:
            key = "".join(str(signals[o]) for o in sorted(outputs))
            probs[key] = probs.get(key, 0.0) + p
            return
        x = sum(signals[k] for k in s_dom[v]) % 2
        z = sum(signals[k] for k in t_dom[v]) % 2
        alpha = (-1) ** x * phi[v] + z * np.pi
        base = reg.copy()
        base.apply(rz(-alpha), v)
        base.apply(H, v)
        for b in (0, 1):
            nxt = base.copy()
            pb = nxt.project(v, b)
            recurse(nxt, v + 1, {**signals, v: b}, p * pb)

    start = Register([np.array([1, 0], complex) if v in zero else plus(0.0) for v in range(n)])
    for a, b in graph.edges:
        start.cz(a, b)
    recurse(start, 0, {}, 1.0)
    return {k: round(val, 10) for k, val in sorted(probs.items())}


def empirical_distribution(samples) -> Dict[str, float]:
    counts: Dict[str, int] = {}
    for s in samples:
        counts[s] = counts.get(s, 0) + 1
    return {k: v / len(samples) for k, v in sorted(counts.items())}


def total_variation(p: Dict[str, float], q: Dict[str, float]) -> float:
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def all_bitstrings(n: int):
    return ["".join(b) for b in itertools.product("01", repeat=n)]
