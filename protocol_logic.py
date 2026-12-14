"""Classical client logic and single-qubit gate recipes of the entanglement-based UBQC protocol.

This module deliberately has no NetSquid/SquidASM/NetQASM imports, so the exact recipes used by
``client_program.py`` and ``server_program.py`` can be unit-tested against an independent
statevector model (see ``ideal_emulator.py`` and ``test_protocol_logic.py``).

Conventions
-----------
* Angles are exchanged and stored as integer labels ``k`` meaning ``k * pi / 4`` (mod 2*pi).
  Sending canonical labels instead of raw floats avoids leaking information through
  physically equivalent but distinguishable encodings (e.g. ``0`` vs ``2*pi``).
* ``Rz(a) = exp(-i a Z / 2)``, ``|+_a> = (|0> + e^{ia}|1>)/sqrt(2)``; EPR pairs are ``|Phi+>``.
* XY-plane measurement at angle ``a``: outcome 0 <-> ``|+_a>``, outcome 1 <-> ``|-_a>``.

Remote state preparation (RSP)
------------------------------
Because Rz is diagonal, ``(Rz(a) x I)|Phi+> = (I x Rz(a))|Phi+>``. If Alice applies ``Rz(theta)``
and then measures her half in the X basis (``H`` followed by a Z measurement) with outcome ``m``,
Bob is left with ``|+_(theta + m*pi)>``. Measuring Alice's half in the Z basis instead leaves Bob
in ``|m> = X^m |0>``; this is used only for graph inputs whose logical input state is ``|0>``.
"""
from __future__ import annotations

import math
import random
from typing import Iterable, List, Mapping, Sequence, Set, Tuple

ANGLE_LABELS = 8          # labels k = 0..7 <-> k * pi / 4
PI_LABEL = ANGLE_LABELS // 2
PI = math.pi

Gate = Tuple[str, int]    # ("rot_Z", label) or ("H", 0)


def angle_to_label(angle: float, tol: float = 1e-9) -> int:
    """Convert an angle in radians (a multiple of pi/4) to its canonical label in 0..7."""
    k = round(angle / (PI / 4))
    if abs(k * PI / 4 - angle) > tol:
        raise ValueError(f"angle {angle} is not a multiple of pi/4; only the UBQC angle set is supported")
    return k % ANGLE_LABELS


def label_to_angle(label: int) -> float:
    return (label % ANGLE_LABELS) * PI / 4


def alice_preparation_gates(theta_label: int, zero_state_input: bool = False) -> List[Gate]:
    """Gates Alice applies to her half of a |Phi+> pair before measuring it in the Z basis.

    * regular node: ``rot_Z(theta)`` then ``H`` -> Bob holds ``|+_(theta + m*pi)>``.
    * ``|0>``-input node (or trap dummy): no gates -> Bob holds ``X^m |0>``.

    ``rot_Z`` is part of the recipe for theta = 0 as well: Bob can time the preparation from the
    arrival of the next pair, so skipping the gate would tell him that theta = 0.
    """
    if zero_state_input:
        return []
    return [("rot_Z", theta_label % ANGLE_LABELS), ("H", 0)]


def bob_measurement_gates(delta_label: int) -> List[Gate]:
    """Gates Bob applies before a Z measurement to measure in the XY plane at angle delta.

    ``H Rz(-delta)`` maps ``|+_delta>`` to ``|0>`` and ``|-_delta>`` to ``|1>``. Bob knows delta, so
    unlike Alice he can leave out the rotation for delta = 0 without revealing anything.
    """
    label = (-delta_label) % ANGLE_LABELS
    return [("rot_Z", label), ("H", 0)] if label else [("H", 0)]


def apply_gates(qubit, gates: Iterable[Gate]) -> None:
    """Apply a gate recipe to a NetQASM ``Qubit`` using exact discrete angles ``label * pi / 4``
    (``rot_Z(n=label, d=2)``), avoiding float-to-(n, d) approximation.

    Every gate in the recipe is executed, also a rotation by 0: the duration must not depend on the
    (secret) angle."""
    for name, label in gates:
        if name == "rot_Z":
            qubit.rot_Z(n=label % ANGLE_LABELS, d=2)
        elif name == "H":
            qubit.H()
        else:
            raise ValueError(f"unknown gate {name}")


def parity(bits: Mapping[int, int] | Sequence[int], domain: Iterable[int]) -> int:
    return sum(bits[k] for k in domain) % 2


def adapted_angle_label(phi_label: int, x: int, z: int) -> int:
    """phi' = (-1)^x phi + z*pi (flow corrections), as a label."""
    sign = -1 if x else 1
    return (sign * phi_label + z * PI_LABEL) % ANGLE_LABELS


def input_byproduct_z(node: int, neighbours: Iterable[int], zero_state_inputs: Set[int],
                      prep_outcomes: Mapping[int, int] | Sequence[int]) -> int:
    """Extra Z byproduct on ``node`` caused by X^m on adjacent |0>-input nodes (X_v CZ = CZ X_v Z_w)."""
    return sum(prep_outcomes[v] for v in neighbours if v in zero_state_inputs) % 2


def delta_label(phi_prime_label: int, theta_label: int, prep_outcome: int, r: int,
                zero_state_input: bool = False) -> int:
    """Measurement instruction sent to Bob.

    * regular node (Bob holds ``|+_(theta + m pi)>``): ``delta = phi' + theta + (m XOR r) pi``.
    * ``|0>``-input node (Bob holds ``X^m |0>``): ``delta = (-1)^m phi' + r pi``.
      NOTE: theta cannot hide phi' on such nodes; only use it where phi' is public (e.g. 0).
    """
    if zero_state_input:
        sign = -1 if prep_outcome else 1
        return (sign * phi_prime_label + r * PI_LABEL) % ANGLE_LABELS
    return (phi_prime_label + theta_label + (prep_outcome ^ r) * PI_LABEL) % ANGLE_LABELS


def draw_keys(rng: random.Random, num_qubits: int) -> Tuple[List[int], List[int]]:
    """Fresh, independent, uniform secret keys for ONE protocol run: theta labels and r bits."""
    theta = [rng.randrange(ANGLE_LABELS) for _ in range(num_qubits)]
    r = [rng.randrange(2) for _ in range(num_qubits)]
    return theta, r


class ClientState:
    """Alice's classical bookkeeping for one run, shared by the SquidASM client and the emulator."""

    def __init__(self, phi: Sequence[float], dependencies: Mapping[int, Mapping[str, Iterable[int]]],
                 neighbours: Mapping[int, Iterable[int]], theta_labels: Sequence[int], r: Sequence[int],
                 zero_state_inputs: Iterable[int] = (), dummies: Iterable[int] = ()):
        self.phi_labels = [angle_to_label(p) for p in phi]
        self.deps = dependencies
        self.neighbours = neighbours
        self.theta = list(theta_labels)
        self.r = list(r)
        self.zero_state_inputs = set(zero_state_inputs)
        self.dummies = set(dummies)
        self.prep_outcomes: List[int] = []
        self.signals: dict[int, int] = {}

    def preparation_gates(self, node: int) -> List[Gate]:
        z_basis = node in self.zero_state_inputs or node in self.dummies
        return alice_preparation_gates(self.theta[node], zero_state_input=z_basis)

    def set_preparation_outcomes(self, outcomes: Sequence[int]) -> None:
        self.prep_outcomes = [int(m) for m in outcomes]

    def next_delta(self, node: int) -> int:
        m, r = self.prep_outcomes[node], self.r[node]
        if node in self.dummies:  # trap dummies: Z-basis state, angle carries no computation
            return delta_label(0, 0, m, r, zero_state_input=True)
        dep = self.deps[node]
        missing = [k for k in list(dep["s"]) + list(dep["t"]) if k not in self.signals]
        if missing:
            raise RuntimeError(f"node {node} depends on unmeasured nodes {missing}; measurement order violates the flow")
        x = parity(self.signals, dep["s"])
        z = parity(self.signals, dep["t"])
        z ^= input_byproduct_z(node, self.neighbours[node], self.zero_state_inputs, self.prep_outcomes)
        phi_prime = adapted_angle_label(self.phi_labels[node], x, z)
        return delta_label(phi_prime, self.theta[node], m, r, zero_state_input=node in self.zero_state_inputs)

    def record_outcome(self, node: int, b: int) -> int:
        s = int(b) ^ self.r[node]
        self.signals[node] = s
        return s

    def outcome_string(self, outputs: Iterable[int]) -> str:
        return "".join(str(self.signals[o]) for o in sorted(outputs))
